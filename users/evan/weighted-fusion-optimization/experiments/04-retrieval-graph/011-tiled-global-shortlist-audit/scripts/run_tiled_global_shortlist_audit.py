#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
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
from animalclef_pipeline.preprocess import (  # noqa: E402
    build_orientation_row_transform,
    build_pre_transform_for_mode,
    compose_image_transforms,
)
from animalclef_pipeline.shortlist.knn import build_knn_from_similarity  # noqa: E402
from animalclef_pipeline.stages import resolve_global_view_modes, resolve_multiview_pool  # noqa: E402
from animalclef_pipeline.utils import set_seed  # noqa: E402


@dataclass(frozen=True)
class TileSpec:
    name: str
    x0: float
    y0: float
    x1: float
    y1: float


class TileCrop:
    def __init__(self, spec: TileSpec):
        self.spec = spec

    def __call__(self, image: Image.Image) -> Image.Image:
        img = image.convert("RGB") if isinstance(image, Image.Image) else image
        width, height = img.size
        x0 = max(0, min(width - 1, int(round(self.spec.x0 * width))))
        y0 = max(0, min(height - 1, int(round(self.spec.y0 * height))))
        x1 = max(x0 + 1, min(width, int(round(self.spec.x1 * width))))
        y1 = max(y0 + 1, min(height, int(round(self.spec.y1 * height))))
        return img.crop((x0, y0, x1, y1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit shortlist coverage with tiled global retrieval")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--protocol", type=str, default="full_labeled_train", choices=["full_labeled_train", "pipeline_val"])
    parser.add_argument("--b-values", type=int, nargs="+", default=DEFAULT_B_VALUES)
    parser.add_argument("--tile-grid", type=str, default="2x2")
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    parser.add_argument("--fuse-mode", type=str, default="rrf", choices=["rrf", "similarity_mean", "similarity_max"])
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--include-global", action="store_true", default=True)
    parser.add_argument("--no-include-global", dest="include_global", action="store_false")
    parser.add_argument("--add-center-tile", action="store_true")
    return parser.parse_args()


def parse_grid(spec: str) -> tuple[int, int]:
    text = str(spec).strip().lower()
    if "x" not in text:
        raise ValueError(f"Expected tile grid like '2x2', got {spec!r}")
    rows_text, cols_text = text.split("x", maxsplit=1)
    rows = int(rows_text)
    cols = int(cols_text)
    if rows < 1 or cols < 1:
        raise ValueError(f"Grid values must be >= 1, got {spec!r}")
    return rows, cols


def build_tile_specs(rows: int, cols: int, overlap: float, add_center: bool) -> list[TileSpec]:
    ov = float(max(0.0, min(0.9, overlap)))
    tile_w = 1.0 / (cols - ov * max(0, cols - 1))
    tile_h = 1.0 / (rows - ov * max(0, rows - 1))
    step_x = tile_w * (1.0 - ov)
    step_y = tile_h * (1.0 - ov)
    specs: list[TileSpec] = []
    for r in range(rows):
        for c in range(cols):
            x0 = min(1.0 - tile_w, c * step_x)
            y0 = min(1.0 - tile_h, r * step_y)
            specs.append(TileSpec(name=f"tile_r{r}_c{c}", x0=x0, y0=y0, x1=x0 + tile_w, y1=y0 + tile_h))
    if add_center and rows > 1 and cols > 1:
        center_w = min(1.0, tile_w)
        center_h = min(1.0, tile_h)
        x0 = 0.5 - center_w / 2.0
        y0 = 0.5 - center_h / 2.0
        specs.append(TileSpec(name="tile_center", x0=max(0.0, x0), y0=max(0.0, y0), x1=min(1.0, x0 + center_w), y1=min(1.0, y0 + center_h)))
    return specs


def _pool_similarity_matrices(mats: list[np.ndarray], mode: str) -> np.ndarray:
    stack = np.stack(mats, axis=0)
    if mode == "similarity_mean":
        return np.mean(stack, axis=0, dtype=np.float32)
    if mode == "similarity_max":
        return np.max(stack, axis=0).astype(np.float32)
    raise ValueError(f"Unsupported similarity fuse mode: {mode}")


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


def compute_similarity_for_view_modes(
    *,
    cfg,
    dataset_name: str,
    meta_df,
    root: str,
    pipes,
    view_modes: list[str],
    pool_method: str,
    row_transform,
    extra_pre_transform=None,
) -> np.ndarray:
    view_sims: list[np.ndarray] = []
    for mode in view_modes:
        view_tf = build_pre_transform_for_mode(
            cfg.preprocessing,
            mode,
            runtime_device=cfg.runtime.device,
            dataset_name=dataset_name,
        )
        if extra_pre_transform is not None:
            view_tf = compose_image_transforms(view_tf, extra_pre_transform)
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


def build_tiled_variant(
    *,
    cfg,
    dataset_name: str,
    meta_df,
    root: str,
    pipes,
    view_modes: list[str],
    pool_method: str,
    row_transform,
    control_similarity: np.ndarray,
    max_k: int,
    tile_specs: list[TileSpec],
    fuse_mode: str,
    include_global: bool,
    rrf_k: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    source_names: list[str] = []
    source_sims: list[np.ndarray] = []
    if include_global:
        source_names.append("global_control")
        source_sims.append(np.asarray(control_similarity, dtype=np.float32))

    tile_metadata: list[dict[str, object]] = []
    for spec in tile_specs:
        tile_sim = compute_similarity_for_view_modes(
            cfg=cfg,
            dataset_name=dataset_name,
            meta_df=meta_df,
            root=root,
            pipes=pipes,
            view_modes=view_modes,
            pool_method=pool_method,
            row_transform=row_transform,
            extra_pre_transform=TileCrop(spec),
        )
        source_names.append(spec.name)
        source_sims.append(tile_sim)
        tile_metadata.append({"name": spec.name, "x0": spec.x0, "y0": spec.y0, "x1": spec.x1, "y1": spec.y1})

    if not source_sims:
        raise RuntimeError("No similarity sources were built for the tiled variant")

    if fuse_mode == "rrf":
        score = np.zeros_like(source_sims[0], dtype=np.float32)
        for sim in source_sims:
            knn_indices, _ = build_knn_from_similarity(sim, k=max_k)
            score += _rrf_score_matrix_from_knn(knn_indices, n_items=score.shape[0], rrf_k=rrf_k)
        np.fill_diagonal(score, -np.inf)
        knn_indices, knn_scores = _topk_from_score_matrix(score, k=max_k)
        return knn_indices, knn_scores, {
            "fuse_mode": fuse_mode,
            "rrf_k": int(rrf_k),
            "include_global": bool(include_global),
            "tile_specs": tile_metadata,
            "sources": source_names,
        }

    fused_similarity = _pool_similarity_matrices(source_sims, fuse_mode)
    knn_indices, knn_scores = build_knn_from_similarity(fused_similarity, k=max_k)
    return knn_indices, knn_scores, {
        "fuse_mode": fuse_mode,
        "include_global": bool(include_global),
        "tile_specs": tile_metadata,
        "sources": source_names,
    }


def summary_markdown(summary: dict[str, object]) -> str:
    lines = [
        f"# Tiled Shortlist Audit: {summary['experiment_name']}",
        "",
        f"- Tile grid: `{summary['tile_grid']}`",
        f"- Tile overlap: `{summary['tile_overlap']}`",
        f"- Fuse mode: `{summary['fuse_mode']}`",
        "",
        "| Dataset | Control R@300 | Variant R@300 | Delta | Control mAP@300 | Variant mAP@300 | Added true pairs @300 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["summary_table"]:
        lines.append(
            "| "
            f"{row['dataset']} | {fmt_metric(row['control_one_way_pair_recall_at_300'])} | {fmt_metric(row['variant_one_way_pair_recall_at_300'])} | "
            f"{fmt_metric(row['delta_one_way_pair_recall_at_300'])} | {fmt_metric(row['control_map_at_300'])} | {fmt_metric(row['variant_map_at_300'])} | "
            f"{row['variant_added_true_pairs_at_300']} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg.validate()
    set_seed(cfg.experiment.seed)

    rows, cols = parse_grid(args.tile_grid)
    tile_specs = build_tile_specs(rows, cols, args.tile_overlap, args.add_center_tile)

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
        view_modes = resolve_global_view_modes(cfg, dataset_name)
        pool_method = resolve_multiview_pool(cfg.preprocessing.multiview_pool)

        control_similarity = compute_similarity_for_view_modes(
            cfg=cfg,
            dataset_name=dataset_name,
            meta_df=eval_df,
            root=dataset_obj.root,
            pipes=global_pipes,
            view_modes=view_modes,
            pool_method=pool_method,
            row_transform=row_transform,
        )
        control_knn_indices, control_knn_scores = build_knn_from_similarity(control_similarity, k=max_k)
        variant_knn_indices, variant_knn_scores, variant_meta = build_tiled_variant(
            cfg=cfg,
            dataset_name=dataset_name,
            meta_df=eval_df,
            root=dataset_obj.root,
            pipes=global_pipes,
            view_modes=view_modes,
            pool_method=pool_method,
            row_transform=row_transform,
            control_similarity=control_similarity,
            max_k=max_k,
            tile_specs=tile_specs,
            fuse_mode=args.fuse_mode,
            include_global=bool(args.include_global),
            rrf_k=int(args.rrf_k),
        )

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
        variant_eval = evaluate_knn_variant(
            variant_name="tiled_variant",
            dataset_dir=dataset_dir,
            dataset_name=dataset_name,
            knn_indices=variant_knn_indices,
            knn_scores=variant_knn_scores,
            b_values=b_values,
            label_ids=label_ids,
            image_ids=image_ids,
            identities=labels_text,
            per_query_positive_counts=per_query_positive_counts,
            true_pairs=true_pairs,
            true_pair_keys_arr=true_pair_keys_arr,
        )

        max_b = int(variant_eval["max_b"])
        control_keys = set(pair_keys(control_eval["shortlist_pair_sets"][max_b]["one_way"], len(eval_df)).tolist())
        variant_keys = set(pair_keys(variant_eval["shortlist_pair_sets"][max_b]["one_way"], len(eval_df)).tolist())
        added_true_keys = (variant_keys - control_keys) & true_pair_key_set
        added_true_df = true_pair_subset_frame(
            true_pairs=true_pairs,
            selected_pair_keys=added_true_keys,
            n_items=len(eval_df),
            image_ids=image_ids,
            identities=labels_text,
        )
        added_true_path = dataset_dir / f"tiled_variant_added_true_pairs_vs_control_one_way_b{max_b:03d}.csv"
        added_true_df.to_csv(added_true_path, index=False)

        control_b300 = metrics_at_b(control_eval, 300)
        variant_b300 = metrics_at_b(variant_eval, 300)
        summary_rows.append(
            {
                "dataset": dataset_name,
                "n_rows": int(len(eval_df)),
                "n_identities": int(eval_df["identity"].nunique()),
                "total_true_pairs": int(true_pairs.shape[0]),
                "control_map_at_300": control_b300["map"],
                "variant_map_at_300": variant_b300["map"],
                "delta_map_at_300": None if control_b300["map"] is None or variant_b300["map"] is None else float(variant_b300["map"] - control_b300["map"]),
                "control_one_way_pair_recall_at_300": control_b300["one_way_pair_recall"],
                "variant_one_way_pair_recall_at_300": variant_b300["one_way_pair_recall"],
                "delta_one_way_pair_recall_at_300": None if control_b300["one_way_pair_recall"] is None or variant_b300["one_way_pair_recall"] is None else float(variant_b300["one_way_pair_recall"] - control_b300["one_way_pair_recall"]),
                "control_mutual_pair_recall_at_300": control_b300["mutual_pair_recall"],
                "variant_mutual_pair_recall_at_300": variant_b300["mutual_pair_recall"],
                "variant_added_true_pairs_at_300": int(len(added_true_keys)),
            }
        )
        datasets_summary[dataset_name] = {
            "dataset": dataset_name,
            "split_info": split_info,
            "view_modes": view_modes,
            "view_pool": pool_method,
            "tile_metadata": variant_meta,
            "control": control_eval,
            "variant": variant_eval,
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
        "tile_grid": args.tile_grid,
        "tile_overlap": float(args.tile_overlap),
        "fuse_mode": args.fuse_mode,
        "include_global": bool(args.include_global),
        "rrf_k": int(args.rrf_k),
        "summary_table": summary_table.to_dict(orient="records"),
        "datasets": datasets_summary,
    }
    write_json(output_root / "summary.json", summary)
    (output_root / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(json.dumps({"experiment_name": summary["experiment_name"], "output_dir": summary["output_dir"]}, indent=2))


if __name__ == "__main__":
    main()
