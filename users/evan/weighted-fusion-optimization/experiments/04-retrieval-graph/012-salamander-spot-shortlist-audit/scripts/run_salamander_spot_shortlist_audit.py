#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
SHARED_DIR = SCRIPT_DIR.parents[1]
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

from _shortlist_audit_utils import (  # noqa: E402
    DEFAULT_B_VALUES,
    build_true_pair_array,
    evaluate_knn_variant,
    fmt_metric,
    metrics_at_b,
    normalize_b_values,
    pair_keys,
    select_eval_frame,
    true_pair_subset_frame,
    write_json,
)
from animalclef_pipeline.config import load_config  # noqa: E402
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata  # noqa: E402
from animalclef_pipeline.embed.pipeline import build_global_pipelines, compute_global_similarity  # noqa: E402
from animalclef_pipeline.preprocess import build_orientation_row_transform, build_pre_transform_for_mode  # noqa: E402
from animalclef_pipeline.preprocess.salamander_spots import (  # noqa: E402
    build_or_load_spot_artifacts,
    cosine_similarity_matrix_from_vectors,
)
from animalclef_pipeline.shortlist.knn import build_knn_from_similarity  # noqa: E402
from animalclef_pipeline.stages import resolve_global_view_modes, resolve_multiview_pool  # noqa: E402
from animalclef_pipeline.utils import set_seed  # noqa: E402


class SquarePadImage:
    def __init__(self, fill: int = 0):
        self.fill = int(fill)

    def __call__(self, image: Image.Image) -> Image.Image:
        img = image.convert("RGB") if isinstance(image, Image.Image) else image
        width, height = img.size
        side = max(width, height)
        canvas = Image.new("RGB", (side, side), (self.fill, self.fill, self.fill))
        canvas.paste(img, ((side - width) // 2, (side - height) // 2))
        return canvas


class SpotMaskRowTransform:
    def __init__(self, mask_by_image_id: dict[str, np.ndarray], background_value: int = 0):
        self.mask_by_image_id = mask_by_image_id
        self.background_value = int(background_value)

    def __call__(self, row, image: Image.Image) -> Image.Image:
        image_id = str(getattr(row, "image_id"))
        mask = self.mask_by_image_id[image_id]
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if mask.shape != rgb.shape[:2]:
            from cv2 import INTER_NEAREST, resize  # lazy import

            mask = resize(mask.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=INTER_NEAREST)
        rgb[np.asarray(mask) <= 0] = self.background_value
        return Image.fromarray(rgb)


def compose_row_transforms(*transforms):
    active = [tf for tf in transforms if tf is not None]
    if not active:
        return None

    def _apply(row, image):
        out = image
        for tf in active:
            out = tf(row, out)
        return out

    return _apply


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Salamander shortlist coverage with spot-derived auxiliary retrieval")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--protocol", type=str, default="full_labeled_train", choices=["full_labeled_train", "pipeline_val"])
    parser.add_argument("--b-values", type=int, nargs="+", default=DEFAULT_B_VALUES)
    parser.add_argument("--variant", type=str, default="geometry_rrf", choices=["geometry_rrf", "geometry_similarity", "spot_global_rrf", "spot_global_similarity"])
    parser.add_argument("--geometry-channel", type=str, default="both", choices=["both", "constellation", "delaunay"])
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--similarity-pool", type=str, default="mean", choices=["mean", "max"])
    return parser.parse_args()


def _topk_from_score_matrix(score_matrix: np.ndarray, *, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_items = int(score_matrix.shape[0])
    k_eff = max(1, min(int(k), max(1, n_items - 1)))
    top_idx = np.argpartition(-score_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
    top_scores = np.take_along_axis(score_matrix, top_idx, axis=1)
    order = np.argsort(-top_scores, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1).astype(np.int32, copy=False)
    top_scores = np.take_along_axis(top_scores, order, axis=1).astype(np.float32, copy=False)
    return top_idx, top_scores


def _rrf_score_matrix_from_knn(knn_indices: np.ndarray, *, n_items: int, rrf_k: int) -> np.ndarray:
    score = np.zeros((n_items, n_items), dtype=np.float32)
    rows = np.arange(n_items, dtype=np.int64)
    for rank in range(int(knn_indices.shape[1])):
        nbrs = np.asarray(knn_indices[:, rank], dtype=np.int64)
        score[rows, nbrs] += np.float32(1.0 / (int(rrf_k) + rank + 1))
    np.fill_diagonal(score, -np.inf)
    return score


def _to_01(sim: np.ndarray) -> np.ndarray:
    out = np.asarray(sim, dtype=np.float32).copy()
    finite = np.isfinite(out)
    out[finite] = 0.5 * (out[finite] + 1.0)
    return np.clip(out, 0.0, 1.0, out=out)


def compute_control_similarity(*, cfg, dataset_name: str, meta_df, root: str, pipes, row_transform) -> np.ndarray:
    view_modes = resolve_global_view_modes(cfg, dataset_name)
    pool_method = resolve_multiview_pool(cfg.preprocessing.multiview_pool)
    view_sims: list[np.ndarray] = []
    for mode in view_modes:
        view_tf = build_pre_transform_for_mode(
            cfg.preprocessing,
            mode,
            runtime_device=cfg.runtime.device,
            dataset_name=dataset_name,
        )
        sim, _ = compute_global_similarity(
            meta_df,
            root=root,
            pipes=pipes,
            pre_transform=view_tf,
            row_transform=row_transform,
        )
        view_sims.append(np.asarray(sim, dtype=np.float32))
    if len(view_sims) == 1:
        return view_sims[0]
    stack = np.stack(view_sims, axis=0)
    if pool_method == "average":
        return np.mean(stack, axis=0, dtype=np.float32)
    if pool_method == "max":
        return np.max(stack, axis=0).astype(np.float32)
    raise RuntimeError(f"Unhandled multiview pool method: {pool_method}")


def compute_geometry_similarity(artifacts, channel: str) -> np.ndarray:
    ch = str(channel).strip().lower()
    if ch == "constellation":
        return _to_01(cosine_similarity_matrix_from_vectors(artifacts.constellation_desc))
    if ch == "delaunay":
        return _to_01(cosine_similarity_matrix_from_vectors(artifacts.delaunay_desc))
    sim_a = _to_01(cosine_similarity_matrix_from_vectors(artifacts.constellation_desc))
    sim_b = _to_01(cosine_similarity_matrix_from_vectors(artifacts.delaunay_desc))
    return 0.5 * (sim_a + sim_b)


def compute_spot_global_similarity(*, cfg, meta_df, root: str, pipes, artifacts, row_transform) -> np.ndarray:
    mask_by_image_id = {
        str(image_id): np.asarray(mask, dtype=np.uint8)
        for image_id, mask in zip(meta_df["image_id"].astype(str).tolist(), artifacts.spot_masks_clean)
    }
    spot_row_transform = compose_row_transforms(
        row_transform,
        SpotMaskRowTransform(mask_by_image_id, background_value=int(cfg.preprocessing.seg_background_value)),
    )
    sim, _ = compute_global_similarity(
        meta_df,
        root=root,
        pipes=pipes,
        pre_transform=SquarePadImage(fill=int(cfg.preprocessing.seg_background_value)),
        row_transform=spot_row_transform,
    )
    return np.asarray(sim, dtype=np.float32)


def fuse_similarity(control_similarity: np.ndarray, auxiliary_similarity: np.ndarray, mode: str) -> np.ndarray:
    if mode == "mean":
        return 0.5 * (np.asarray(control_similarity, dtype=np.float32) + np.asarray(auxiliary_similarity, dtype=np.float32))
    return np.maximum(np.asarray(control_similarity, dtype=np.float32), np.asarray(auxiliary_similarity, dtype=np.float32)).astype(np.float32)


def summary_markdown(summary: dict[str, object]) -> str:
    lines = [
        f"# Salamander Spot Shortlist Audit: {summary['experiment_name']}",
        "",
        f"- Variant: `{summary['variant']}`",
        f"- Geometry channel: `{summary['geometry_channel']}`",
        "",
        "| Dataset | Control R@300 | Auxiliary R@300 | Fused R@300 | Fused delta | Added true pairs @300 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["summary_table"]:
        lines.append(
            "| "
            f"{row['dataset']} | {fmt_metric(row['control_one_way_pair_recall_at_300'])} | {fmt_metric(row['aux_one_way_pair_recall_at_300'])} | "
            f"{fmt_metric(row['fused_one_way_pair_recall_at_300'])} | {fmt_metric(row['delta_one_way_pair_recall_at_300'])} | {row['fused_added_true_pairs_at_300']} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg.validate()
    set_seed(cfg.experiment.seed)

    output_root = Path(args.output_dir).expanduser() if args.output_dir else Path(cfg.logging.save_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_obj, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
    if not bundles:
        raise RuntimeError("No datasets selected. Check config.data.datasets")

    global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
    max_k = max(int(cfg.retrieval.k), max(int(v) for v in args.b_values))
    b_values = normalize_b_values(args.b_values, max_k=max_k)
    summary_rows: list[dict[str, object]] = []
    datasets_summary: dict[str, object] = {}

    for bundle in bundles:
        dataset_name = bundle.name
        if dataset_name != "SalamanderID2025":
            raise ValueError("This experiment is Salamander-only by design")

        dataset_dir = output_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        eval_df, split_info = select_eval_frame(cfg, bundle, args.protocol)
        if eval_df.empty:
            continue

        labels_text = eval_df["identity"].astype(str).to_numpy()
        image_ids = eval_df["image_id"].astype(str).to_numpy()
        label_ids, _ = pd.factorize(labels_text)
        label_ids = np.asarray(label_ids, dtype=np.int32)
        per_query_positive_counts = np.bincount(label_ids)[label_ids] - 1
        true_pairs = build_true_pair_array(label_ids)
        true_pair_keys_arr = pair_keys(true_pairs, n_items=len(eval_df))
        true_pair_key_set = set(true_pair_keys_arr.tolist())

        row_transform = build_orientation_row_transform(cfg.preprocessing, dataset_name, apply_to="global")
        control_similarity = compute_control_similarity(
            cfg=cfg,
            dataset_name=dataset_name,
            meta_df=eval_df,
            root=dataset_obj.root,
            pipes=global_pipes,
            row_transform=row_transform,
        )
        control_knn_indices, control_knn_scores = build_knn_from_similarity(control_similarity, k=max_k)

        artifacts = build_or_load_spot_artifacts(
            eval_df,
            dataset_obj.root,
            cfg=cfg.local.salamander_spot,
            local_long_edge=int(cfg.global_model.miew_image_size if "miew" in str(cfg.global_model.primary_model).lower() else cfg.global_model.mega_image_size),
            runtime_device=cfg.runtime.device,
            cache_root=output_root,
        )
        if args.variant.startswith("geometry"):
            auxiliary_similarity = compute_geometry_similarity(artifacts, args.geometry_channel)
            auxiliary_meta = {"kind": "geometry", "channel": args.geometry_channel}
        else:
            auxiliary_similarity = compute_spot_global_similarity(
                cfg=cfg,
                meta_df=eval_df,
                root=dataset_obj.root,
                pipes=global_pipes,
                artifacts=artifacts,
                row_transform=row_transform,
            )
            auxiliary_meta = {"kind": "spot_global"}

        aux_knn_indices, aux_knn_scores = build_knn_from_similarity(auxiliary_similarity, k=max_k)
        if args.variant.endswith("_rrf"):
            score = _rrf_score_matrix_from_knn(control_knn_indices, n_items=len(eval_df), rrf_k=int(args.rrf_k))
            score += _rrf_score_matrix_from_knn(aux_knn_indices, n_items=len(eval_df), rrf_k=int(args.rrf_k))
            np.fill_diagonal(score, -np.inf)
            fused_knn_indices, fused_knn_scores = _topk_from_score_matrix(score, k=max_k)
            fused_meta = {"fuse_mode": "rrf", "rrf_k": int(args.rrf_k)}
        else:
            fused_similarity = fuse_similarity(control_similarity, auxiliary_similarity, args.similarity_pool)
            fused_knn_indices, fused_knn_scores = build_knn_from_similarity(fused_similarity, k=max_k)
            fused_meta = {"fuse_mode": f"similarity_{args.similarity_pool}"}

        control_eval = evaluate_knn_variant(
            variant_name="control",
            dataset_dir=dataset_dir,
            dataset_name=dataset_name,
            knn_indices=control_knn_indices,
            knn_scores=control_knn_scores,
            b_values=b_values,
            label_ids=label_ids,
            image_ids=image_ids,
            identities=labels_text,
            per_query_positive_counts=per_query_positive_counts,
            true_pairs=true_pairs,
            true_pair_keys_arr=true_pair_keys_arr,
        )
        aux_eval = evaluate_knn_variant(
            variant_name="auxiliary_only",
            dataset_dir=dataset_dir,
            dataset_name=dataset_name,
            knn_indices=aux_knn_indices,
            knn_scores=aux_knn_scores,
            b_values=b_values,
            label_ids=label_ids,
            image_ids=image_ids,
            identities=labels_text,
            per_query_positive_counts=per_query_positive_counts,
            true_pairs=true_pairs,
            true_pair_keys_arr=true_pair_keys_arr,
        )
        fused_eval = evaluate_knn_variant(
            variant_name="fused_variant",
            dataset_dir=dataset_dir,
            dataset_name=dataset_name,
            knn_indices=fused_knn_indices,
            knn_scores=fused_knn_scores,
            b_values=b_values,
            label_ids=label_ids,
            image_ids=image_ids,
            identities=labels_text,
            per_query_positive_counts=per_query_positive_counts,
            true_pairs=true_pairs,
            true_pair_keys_arr=true_pair_keys_arr,
        )

        max_b = int(fused_eval["max_b"])
        control_keys = set(pair_keys(control_eval["shortlist_pair_sets"][max_b]["one_way"], len(eval_df)).tolist())
        fused_keys = set(pair_keys(fused_eval["shortlist_pair_sets"][max_b]["one_way"], len(eval_df)).tolist())
        added_true_keys = (fused_keys - control_keys) & true_pair_key_set
        added_true_df = true_pair_subset_frame(
            true_pairs=true_pairs,
            selected_pair_keys=added_true_keys,
            n_items=len(eval_df),
            image_ids=image_ids,
            identities=labels_text,
        )
        added_true_path = dataset_dir / f"fused_variant_added_true_pairs_vs_control_one_way_b{max_b:03d}.csv"
        added_true_df.to_csv(added_true_path, index=False)

        control_b300 = metrics_at_b(control_eval, 300)
        aux_b300 = metrics_at_b(aux_eval, 300)
        fused_b300 = metrics_at_b(fused_eval, 300)
        summary_rows.append(
            {
                "dataset": dataset_name,
                "n_rows": int(len(eval_df)),
                "n_identities": int(eval_df["identity"].nunique()),
                "total_true_pairs": int(true_pairs.shape[0]),
                "control_one_way_pair_recall_at_300": control_b300["one_way_pair_recall"],
                "aux_one_way_pair_recall_at_300": aux_b300["one_way_pair_recall"],
                "fused_one_way_pair_recall_at_300": fused_b300["one_way_pair_recall"],
                "delta_one_way_pair_recall_at_300": None if control_b300["one_way_pair_recall"] is None or fused_b300["one_way_pair_recall"] is None else float(fused_b300["one_way_pair_recall"] - control_b300["one_way_pair_recall"]),
                "control_map_at_300": control_b300["map"],
                "aux_map_at_300": aux_b300["map"],
                "fused_map_at_300": fused_b300["map"],
                "fused_added_true_pairs_at_300": int(len(added_true_keys)),
            }
        )
        datasets_summary[dataset_name] = {
            "dataset": dataset_name,
            "split_info": split_info,
            "auxiliary_meta": auxiliary_meta,
            "fused_meta": fused_meta,
            "control": control_eval,
            "auxiliary": aux_eval,
            "fused": fused_eval,
            "artifacts": {
                "added_true_pairs_vs_control": str(added_true_path),
            },
        }

    summary_table = pd.DataFrame(summary_rows).sort_values("dataset")
    summary_table.to_csv(output_root / "summary_table.csv", index=False)
    summary = {
        "experiment_name": str(cfg.experiment.name),
        "config_path": str(Path(args.config).expanduser().resolve()),
        "output_dir": str(output_root.resolve()),
        "protocol": args.protocol,
        "variant": args.variant,
        "geometry_channel": args.geometry_channel,
        "summary_table": summary_table.to_dict(orient="records"),
        "datasets": datasets_summary,
    }
    write_json(output_root / "summary.json", summary)
    (output_root / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(json.dumps({"experiment_name": summary["experiment_name"], "output_dir": summary["output_dir"]}, indent=2))


if __name__ == "__main__":
    main()
