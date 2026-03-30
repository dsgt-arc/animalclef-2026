#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from animalclef_pipeline.config import load_config
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata, make_image_dataset
from animalclef_pipeline.dataset_split import prepare_dataset_split
from animalclef_pipeline.embed.pipeline import build_global_pipelines
from animalclef_pipeline.preprocess import (
    build_orientation_row_transform,
    build_pre_transform_for_mode,
    compose_image_transforms,
    transform_uses_cuda,
)
from animalclef_pipeline.shortlist.knn import build_knn_from_similarity
from animalclef_pipeline.shortlist.mutual import build_pairs_from_knn
from animalclef_pipeline.shortlist.rerank import apply_retrieval_rerank
from animalclef_pipeline.stages import resolve_global_view_modes, resolve_multiview_pool
from animalclef_pipeline.utils import cosine_to_01, set_seed


DEFAULT_B_VALUES = [10, 20, 50, 100, 300]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit shortlist coverage for single and dual global backbones")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output override; defaults to logging.save_dir in the config",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default="full_labeled_train",
        choices=["full_labeled_train", "pipeline_val"],
        help="Evaluation set. Use full labeled train by default; pipeline_val mirrors the repo split logic.",
    )
    parser.add_argument(
        "--b-values",
        type=int,
        nargs="+",
        default=DEFAULT_B_VALUES,
        help="Requested shortlist budgets B. Default: 10 20 50 100 300",
    )
    parser.add_argument(
        "--combine-mode",
        type=str,
        default="similarity_fuse",
        choices=["similarity_fuse", "concat"],
        help=(
            "How to combine multiple global backbones. similarity_fuse averages per-model cosine similarities; "
            "concat concatenates the per-model TTA-fused embedding blocks and applies one final L2 normalization."
        ),
    )
    return parser.parse_args()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _use_identity_grouped_cv(cfg) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    return strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}


def _normalize_b_values(values: list[int], max_k: int) -> list[int]:
    out = sorted({max(1, min(int(v), int(max_k))) for v in values})
    if not out:
        out = [max(1, int(max_k))]
    return out


def _select_eval_frame(cfg, bundle, protocol: str) -> tuple[pd.DataFrame, dict[str, object]]:
    if protocol == "full_labeled_train":
        labeled = bundle.train_df.dropna(subset=["identity"]).copy()
        return labeled, {
            "protocol": protocol,
            "n_rows": int(len(labeled)),
            "n_identities": int(labeled["identity"].nunique()) if not labeled.empty else 0,
            "split_strategy_used": "full_labeled_train",
        }

    with tempfile.TemporaryDirectory(prefix="ac-shortlist-audit-") as tmpdir:
        split_state = prepare_dataset_split(
            cfg=cfg,
            bundle=bundle,
            out_root=Path(tmpdir),
            use_identity_cv=_use_identity_grouped_cv(cfg),
        )
        eval_df = split_state.val_df.copy()
        split_info = dict(split_state.split_info)
    split_info["protocol"] = protocol
    return eval_df, split_info


def _build_true_pair_array(label_ids: np.ndarray) -> np.ndarray:
    groups: dict[int, list[int]] = {}
    for idx, label in enumerate(np.asarray(label_ids, dtype=np.int32).tolist()):
        groups.setdefault(int(label), []).append(int(idx))

    chunks: list[np.ndarray] = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        arr = np.asarray(idxs, dtype=np.int32)
        ii, jj = np.triu_indices(arr.shape[0], k=1)
        chunks.append(np.stack([arr[ii], arr[jj]], axis=1))

    if not chunks:
        return np.empty((0, 2), dtype=np.int32)
    return np.concatenate(chunks, axis=0).astype(np.int32, copy=False)


def _pair_keys(pairs: np.ndarray, n_items: int) -> np.ndarray:
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    return arr[:, 0] * np.int64(n_items) + arr[:, 1]


def _average_precision_at_k(rel: np.ndarray, positive_counts: np.ndarray) -> float | None:
    if rel.size == 0:
        return None
    rel_int = rel.astype(np.int32, copy=False)
    cum_hits = np.cumsum(rel_int, axis=1)
    ranks = np.arange(1, rel.shape[1] + 1, dtype=np.float32)
    precision = cum_hits / ranks
    denom = np.minimum(np.asarray(positive_counts, dtype=np.int32), rel.shape[1]).astype(np.float32)
    denom[denom <= 0] = 1.0
    ap = np.sum(precision * rel_int, axis=1) / denom
    return float(np.mean(ap))


def _directed_curve(
    is_positive: np.ndarray,
    positive_counts: np.ndarray,
    report_b_values: list[int] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rel_int = is_positive.astype(np.int32, copy=False)
    cum_hits = np.cumsum(rel_int, axis=1)
    total_hits_by_rank = np.sum(cum_hits, axis=0)
    total_directed_positives = int(np.sum(positive_counts))
    n_queries = int(is_positive.shape[0])
    eligible_mask = positive_counts > 0
    eligible_queries = int(np.sum(eligible_mask))

    curve: list[dict[str, object]] = []
    for rank in range(1, is_positive.shape[1] + 1):
        hits = int(total_hits_by_rank[rank - 1])
        predictions = int(n_queries * rank)
        precision = float(hits / max(1, predictions))
        recall = float(hits / max(1, total_directed_positives)) if total_directed_positives > 0 else None
        curve.append(
            {
                "b": rank,
                "directed_hits": hits,
                "directed_predictions": predictions,
                "precision": precision,
                "recall": recall,
            }
        )

    requested_ks = [] if report_b_values is None else [int(k) for k in report_b_values if int(k) > 0]
    report_ks = sorted({10, 100, 300, is_positive.shape[1], *requested_ks})
    query_metrics: dict[str, object] = {
        "n_queries": n_queries,
        "n_queries_with_positive": eligible_queries,
        "query_with_positive_rate": float(eligible_queries / max(1, n_queries)),
        "total_directed_positives": total_directed_positives,
    }
    for k in report_ks:
        k_eff = min(int(k), int(is_positive.shape[1]))
        hits = cum_hits[:, k_eff - 1]
        query_metrics[f"directed_precision_at_{k_eff}"] = float(np.sum(hits) / max(1, n_queries * k_eff))
        query_metrics[f"mean_query_recall_at_{k_eff}"] = (
            float(np.mean(hits[eligible_mask] / positive_counts[eligible_mask]))
            if eligible_queries > 0
            else None
        )
        query_metrics[f"map_at_{k_eff}"] = (
            _average_precision_at_k(is_positive[eligible_mask, :k_eff], positive_counts[eligible_mask])
            if eligible_queries > 0
            else None
        )

    return curve, query_metrics


def _shortlist_metrics(
    *,
    knn_indices: np.ndarray,
    true_pair_keys: np.ndarray,
    n_items: int,
    b_values: list[int],
) -> tuple[list[dict[str, object]], dict[int, dict[str, np.ndarray]]]:
    true_pair_key_set = set(np.asarray(true_pair_keys, dtype=np.int64).tolist())
    total_true_pairs = int(len(true_pair_key_set))
    diagnostics: dict[int, dict[str, np.ndarray]] = {}
    rows: list[dict[str, object]] = []

    for b in b_values:
        b_eff = min(int(b), int(knn_indices.shape[1]))
        topb = knn_indices[:, :b_eff]
        row: dict[str, object] = {
            "b_requested": int(b),
            "b_effective": int(b_eff),
            "total_true_pairs": total_true_pairs,
        }
        for mutual in (False, True):
            prefix = "mutual" if mutual else "one_way"
            pairs = np.asarray(build_pairs_from_knn(topb, mutual=mutual), dtype=np.int32)
            if pairs.size == 0:
                pairs = np.empty((0, 2), dtype=np.int32)
            keys = _pair_keys(pairs, n_items)
            key_set = set(keys.tolist())
            true_hits = int(sum(1 for key in key_set if key in true_pair_key_set))
            n_pairs = int(pairs.shape[0])
            precision = float(true_hits / max(1, n_pairs)) if n_pairs > 0 else None
            recall = float(true_hits / max(1, total_true_pairs)) if total_true_pairs > 0 else None
            row[f"{prefix}_n_pairs"] = n_pairs
            row[f"{prefix}_n_true_pairs"] = true_hits
            row[f"{prefix}_pair_precision"] = precision
            row[f"{prefix}_pair_recall"] = recall
            row[f"{prefix}_all_true_pairs_recovered"] = bool(total_true_pairs > 0 and true_hits == total_true_pairs)
            diagnostics.setdefault(int(b_eff), {})[prefix] = pairs
        rows.append(row)

    return rows, diagnostics


def _missing_pairs_frame(
    *,
    true_pairs: np.ndarray,
    covered_pairs: np.ndarray,
    n_items: int,
    image_ids: np.ndarray,
    identities: np.ndarray,
) -> pd.DataFrame:
    true_keys = _pair_keys(true_pairs, n_items)
    covered_key_set = set(_pair_keys(covered_pairs, n_items).tolist())
    keep_mask = np.asarray([key not in covered_key_set for key in true_keys], dtype=bool)
    missing = true_pairs[keep_mask]
    if missing.size == 0:
        return pd.DataFrame(columns=["index_a", "index_b", "image_id_a", "image_id_b", "identity"])
    return pd.DataFrame(
        {
            "index_a": missing[:, 0],
            "index_b": missing[:, 1],
            "image_id_a": image_ids[missing[:, 0]],
            "image_id_b": image_ids[missing[:, 1]],
            "identity": identities[missing[:, 0]],
        }
    )


def _plot_directed_pr_curve(
    curve_df: pd.DataFrame,
    output_path: Path,
    dataset_name: str,
    b_markers: list[int],
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(curve_df["recall"], curve_df["precision"], linewidth=2.0, color="#1f4e79")
    for b in b_markers:
        marker = curve_df.loc[curve_df["b"] == b]
        if marker.empty:
            continue
        x = float(marker["recall"].iloc[0])
        y = float(marker["precision"].iloc[0])
        ax.scatter([x], [y], color="#c23b22", s=28)
        ax.annotate(f"B={b}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_title(f"{dataset_name}: Directed Precision-Recall Through Top-K")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_shortlist_pair_pr(
    metrics_df: pd.DataFrame,
    output_path: Path,
    dataset_name: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for prefix, label, color in (
        ("one_way", "One-way shortlist", "#1f4e79"),
        ("mutual", "Mutual shortlist", "#c23b22"),
    ):
        recall_col = f"{prefix}_pair_recall"
        precision_col = f"{prefix}_pair_precision"
        ax.plot(
            metrics_df[recall_col],
            metrics_df[precision_col],
            marker="o",
            linewidth=1.8,
            label=label,
            color=color,
        )
        for _, row in metrics_df.iterrows():
            x = row[recall_col]
            y = row[precision_col]
            if pd.isna(x) or pd.isna(y):
                continue
            ax.annotate(
                f"B={int(row['b_effective'])}",
                (float(x), float(y)),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    ax.set_title(f"{dataset_name}: Same-ID Pair PR by Shortlist Budget")
    ax.set_xlabel("Pair Recall")
    ax.set_ylabel("Pair Precision")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _fmt(value: object) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _backbone_label(primary: str, secondary: str | None) -> str:
    if secondary:
        return f"{primary} + {secondary}"
    return str(primary)


def _combine_definition(mode: str) -> str:
    if mode == "similarity_fuse":
        return "equal-weight average of per-model cosine similarity matrices"
    return "concatenate per-model TTA-fused embedding blocks, then L2 normalize once and apply cosine"


def _summary_markdown(summary: dict[str, object]) -> str:
    lines = [
        f"# Shortlist Coverage Audit: {summary['experiment_name']}",
        "",
        f"- Global models: `{summary['backbone']}`",
        f"- Combine mode: `{summary['combine_mode']}`",
        f"- Combine definition: `{summary['combine_definition']}`",
        f"- Protocol: `{summary['protocol']}`",
        f"- Config: `{summary['config_path']}`",
        f"- Requested B values: `{summary['b_values']}`",
        f"- Effective B values: `{summary.get('effective_b_values') or summary['b_values']}`",
        f"- Global TTA: `hflip={summary['global_tta_hflip']}`, `vflip={summary['global_tta_vflip']}`",
    ]
    dataset_modes = summary.get("preprocessing_dataset_modes") or {}
    if dataset_modes:
        lines.append(f"- Dataset preprocessing: `{json.dumps(dataset_modes, sort_keys=True)}`")
    effective_b_values = [int(b) for b in summary.get("effective_b_values") or summary["b_values"]]
    header = ["Dataset", "Images", "IDs", "True pairs"]
    header.extend(f"mAP@{b}" for b in effective_b_values)
    header.extend(f"One-way R@{b}" for b in effective_b_values)
    header.extend(f"Mutual R@{b}" for b in effective_b_values)
    align = ["---", "---:", "---:", "---:"]
    align.extend("---:" for _ in range(len(header) - 4))
    lines.extend([
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ])
    for row in summary["summary_table"]:
        values = [
            str(row["dataset"]),
            str(row["n_rows"]),
            str(row["n_identities"]),
            str(row["total_true_pairs"]),
        ]
        values.extend(_fmt(row.get(f"map_at_{b}")) for b in effective_b_values)
        values.extend(_fmt(row.get(f"one_way_pair_recall_at_{b}")) for b in effective_b_values)
        values.extend(_fmt(row.get(f"mutual_pair_recall_at_{b}")) for b in effective_b_values)
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    return "\n".join(lines) + "\n"


def _run_extractor_with_safe_workers(
    extractor: object,
    dataset,
    *,
    transform: object | None,
):
    requested_workers = getattr(extractor, "num_workers", None)
    if requested_workers is None or not transform_uses_cuda(transform):
        return extractor(dataset)

    try:
        requested_workers_int = int(requested_workers)
    except (TypeError, ValueError):
        return extractor(dataset)
    if requested_workers_int <= 0:
        return extractor(dataset)

    extractor.num_workers = 0
    try:
        return extractor(dataset)
    finally:
        extractor.num_workers = requested_workers


def _as_embedding_matrix(raw_emb) -> np.ndarray:
    """Coerce common extractor outputs into a 2D float32 embedding matrix."""
    if hasattr(raw_emb, "features"):
        raw_emb = raw_emb.features

    if hasattr(raw_emb, "detach"):
        raw_emb = raw_emb.detach()
        if hasattr(raw_emb, "cpu"):
            raw_emb = raw_emb.cpu()
        if hasattr(raw_emb, "numpy"):
            raw_emb = raw_emb.numpy()
    elif isinstance(raw_emb, dict) and raw_emb:
        raw_emb = next(iter(raw_emb.values()))
    elif isinstance(raw_emb, (tuple, list)) and raw_emb:
        raw_emb = raw_emb[0]

    emb = np.asarray(raw_emb, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape={emb.shape}")
    return emb


def _group_pipes(pipes) -> tuple[list[str], dict[str, list[object]]]:
    grouped: dict[str, list[object]] = {}
    order: list[str] = []
    for pipe in pipes:
        if pipe.tta_group not in grouped:
            grouped[pipe.tta_group] = []
            order.append(pipe.tta_group)
        grouped[pipe.tta_group].append(pipe)
    return order, grouped


def _extract_group_embeddings(
    *,
    meta_df,
    root: str,
    pipes,
    pre_transform: object | None = None,
    row_transform: object | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    group_order, grouped = _group_pipes(pipes)
    n_rows = int(len(meta_df))
    embeddings: dict[str, np.ndarray] = {}

    for group_name in group_order:
        emb_sum: np.ndarray | None = None
        for pipe in grouped[group_name]:
            transform = compose_image_transforms(pre_transform, pipe.base_transform)
            ds = make_image_dataset(
                meta_df,
                root=root,
                transform=transform,
                load_label=True,
                row_transform=row_transform,
            )
            raw_emb = _run_extractor_with_safe_workers(
                pipe.extractor,
                ds,
                transform=transform,
            )
            emb = _as_embedding_matrix(raw_emb)
            if emb.shape[0] != n_rows:
                raise ValueError(
                    f"Embedding row mismatch for {pipe.name}: got {emb.shape[0]}, expected {n_rows}"
                )
            emb_sum = emb if emb_sum is None else emb_sum + emb

        if emb_sum is None:
            raise RuntimeError(f"No embeddings produced for group '{group_name}'")
        embeddings[group_name] = np.asarray(emb_sum, dtype=np.float32)

    return group_order, embeddings


def _similarity_from_embeddings(emb: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.clip(norms, 1e-12, None)
    cos = np.clip(emb_norm @ emb_norm.T, -1.0, 1.0).astype(np.float32)
    return cosine_to_01(cos).astype(np.float32)


def _combine_group_embeddings(
    *,
    group_order: list[str],
    embeddings: dict[str, np.ndarray],
    combine_mode: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not group_order:
        raise RuntimeError("No global embedding groups available for combination")

    per_model_similarity = {
        name: _similarity_from_embeddings(embeddings[name])
        for name in group_order
    }

    if combine_mode == "similarity_fuse" or len(group_order) == 1:
        fused = np.mean(
            np.stack([per_model_similarity[name] for name in group_order], axis=0),
            axis=0,
            dtype=np.float32,
        )
        return fused.astype(np.float32), per_model_similarity

    if combine_mode == "concat":
        concat_emb = np.concatenate([embeddings[name] for name in group_order], axis=1).astype(np.float32, copy=False)
        fused = _similarity_from_embeddings(concat_emb)
        return fused, per_model_similarity

    raise ValueError(f"Unsupported combine_mode: {combine_mode}")


def run_embedding_with_mode(
    *,
    cfg,
    dataset_name: str,
    meta_df,
    root: str,
    pipes,
    view_modes: list[str],
    pool_method: str,
    combine_mode: str,
    row_transform: object | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    view_sims: list[np.ndarray] = []
    per_view_meta: list[dict[str, object]] = []

    for mode in view_modes:
        view_tf = build_pre_transform_for_mode(
            cfg.preprocessing,
            mode,
            runtime_device=cfg.runtime.device,
            dataset_name=dataset_name,
        )
        group_order, embeddings = _extract_group_embeddings(
            meta_df=meta_df,
            root=root,
            pipes=pipes,
            pre_transform=view_tf,
            row_transform=row_transform,
        )
        sim, per_model_similarity = _combine_group_embeddings(
            group_order=group_order,
            embeddings=embeddings,
            combine_mode=combine_mode,
        )
        view_sims.append(sim)
        per_view_meta.append(
            {
                "view_mode": mode,
                "global_models": group_order,
                "embedding_dims": {name: int(embeddings[name].shape[1]) for name in group_order},
                "similarity_shapes": {name: list(per_model_similarity[name].shape) for name in group_order},
            }
        )

    if not view_sims:
        raise RuntimeError(
            f"No global similarity views computed for dataset '{dataset_name}' and modes={view_modes}."
        )
    if len(view_sims) == 1:
        pooled = view_sims[0]
    else:
        stack = np.stack(view_sims, axis=0)
        if pool_method == "average":
            pooled = np.mean(stack, axis=0, dtype=np.float32)
        elif pool_method == "max":
            pooled = np.max(stack, axis=0).astype(np.float32)
        else:
            raise RuntimeError(f"Unhandled multiview pool method: {pool_method}")

    return pooled.astype(np.float32), {
        "combine_mode": combine_mode,
        "combine_definition": _combine_definition(combine_mode),
        "views": per_view_meta,
    }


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
    b_values = _normalize_b_values(args.b_values, max_k=max_k)
    summary_rows: list[dict[str, object]] = []
    datasets_summary: dict[str, object] = {}
    backbone_label = _backbone_label(cfg.global_model.primary_model, cfg.global_model.secondary_model)

    for bundle in bundles:
        dataset_name = bundle.name
        dataset_dir = output_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        eval_df, split_info = _select_eval_frame(cfg, bundle, args.protocol)
        if eval_df.empty:
            continue

        labels_text = eval_df["identity"].astype(str).to_numpy()
        image_ids = eval_df["image_id"].astype(str).to_numpy()
        label_ids, _ = pd.factorize(labels_text)
        label_ids = np.asarray(label_ids, dtype=np.int32)
        per_query_positive_counts = np.bincount(label_ids)[label_ids] - 1
        true_pairs = _build_true_pair_array(label_ids)
        true_pair_keys = _pair_keys(true_pairs, n_items=len(eval_df))

        global_row_transform = build_orientation_row_transform(
            cfg.preprocessing,
            dataset_name,
            apply_to="global",
        )
        view_modes = resolve_global_view_modes(cfg, dataset_name)
        pool_method = resolve_multiview_pool(cfg.preprocessing.multiview_pool)

        raw_similarity, combine_metadata = run_embedding_with_mode(
            cfg=cfg,
            dataset_name=dataset_name,
            meta_df=eval_df,
            root=dataset_obj.root,
            pipes=global_pipes,
            view_modes=view_modes,
            pool_method=pool_method,
            combine_mode=args.combine_mode,
            row_transform=global_row_transform,
        )
        similarity, rerank_metadata = apply_retrieval_rerank(raw_similarity, cfg.retrieval.rerank)
        knn_indices, knn_scores = build_knn_from_similarity(similarity, k=max_k)
        np.save(dataset_dir / "knn_indices.npy", knn_indices)
        np.save(dataset_dir / "knn_scores.npy", knn_scores)

        is_positive = label_ids[knn_indices] == label_ids[:, None]
        directed_curve, query_metrics = _directed_curve(
            is_positive,
            per_query_positive_counts,
            report_b_values=b_values,
        )
        directed_curve_df = pd.DataFrame(directed_curve)
        directed_curve_df.to_csv(dataset_dir / "directed_pr_curve.csv", index=False)

        shortlist_rows, shortlist_pair_sets = _shortlist_metrics(
            knn_indices=knn_indices,
            true_pair_keys=true_pair_keys,
            n_items=len(eval_df),
            b_values=b_values,
        )
        shortlist_df = pd.DataFrame(shortlist_rows)
        shortlist_df.to_csv(dataset_dir / "shortlist_pair_metrics.csv", index=False)

        max_b = max(int(row["b_effective"]) for row in shortlist_rows)
        missing_one_way = _missing_pairs_frame(
            true_pairs=true_pairs,
            covered_pairs=shortlist_pair_sets[max_b]["one_way"],
            n_items=len(eval_df),
            image_ids=image_ids,
            identities=labels_text,
        )
        missing_mutual = _missing_pairs_frame(
            true_pairs=true_pairs,
            covered_pairs=shortlist_pair_sets[max_b]["mutual"],
            n_items=len(eval_df),
            image_ids=image_ids,
            identities=labels_text,
        )
        missing_one_way.to_csv(dataset_dir / f"missing_true_pairs_one_way_b{max_b:03d}.csv", index=False)
        missing_mutual.to_csv(dataset_dir / f"missing_true_pairs_mutual_b{max_b:03d}.csv", index=False)

        _plot_directed_pr_curve(
            directed_curve_df,
            dataset_dir / "directed_pr_curve.png",
            dataset_name,
            b_markers=b_values,
        )
        _plot_shortlist_pair_pr(
            shortlist_df,
            dataset_dir / "shortlist_pair_pr_curve.png",
            dataset_name,
        )

        query_payload = dict(query_metrics)
        _write_json(dataset_dir / "query_metrics.json", query_payload)

        row: dict[str, object] = {
            "dataset": dataset_name,
            "n_rows": int(len(eval_df)),
            "n_identities": int(eval_df["identity"].nunique()),
            "total_true_pairs": int(true_pairs.shape[0]),
        }
        for metric_name, metric_value in query_metrics.items():
            if metric_name.startswith(("map_at_", "mean_query_recall_at_", "directed_precision_at_")):
                row[metric_name] = metric_value
        for _, metric_row in shortlist_df.iterrows():
            b_eff = int(metric_row["b_effective"])
            row[f"one_way_pair_recall_at_{b_eff}"] = metric_row["one_way_pair_recall"]
            row[f"mutual_pair_recall_at_{b_eff}"] = metric_row["mutual_pair_recall"]
            row[f"one_way_pair_precision_at_{b_eff}"] = metric_row["one_way_pair_precision"]
            row[f"mutual_pair_precision_at_{b_eff}"] = metric_row["mutual_pair_precision"]

        summary_rows.append(row)
        datasets_summary[dataset_name] = {
            "dataset": dataset_name,
            "split_info": split_info,
            "view_modes": view_modes,
            "view_pool": pool_method,
            "combine_metadata": combine_metadata,
            "rerank_metadata": rerank_metadata,
            "query_metrics": query_payload,
            "shortlist_pair_metrics": shortlist_rows,
            "artifacts": {
                "knn_indices": str(dataset_dir / "knn_indices.npy"),
                "knn_scores": str(dataset_dir / "knn_scores.npy"),
                "directed_pr_curve_csv": str(dataset_dir / "directed_pr_curve.csv"),
                "shortlist_pair_metrics_csv": str(dataset_dir / "shortlist_pair_metrics.csv"),
                "query_metrics_json": str(dataset_dir / "query_metrics.json"),
                "directed_pr_curve_png": str(dataset_dir / "directed_pr_curve.png"),
                "shortlist_pair_pr_curve_png": str(dataset_dir / "shortlist_pair_pr_curve.png"),
                "missing_true_pairs_one_way": str(dataset_dir / f"missing_true_pairs_one_way_b{max_b:03d}.csv"),
                "missing_true_pairs_mutual": str(dataset_dir / f"missing_true_pairs_mutual_b{max_b:03d}.csv"),
            },
        }

    summary_table = pd.DataFrame(summary_rows).sort_values("dataset")
    summary_table.to_csv(output_root / "summary_table.csv", index=False)
    summary = {
        "experiment_name": str(cfg.experiment.name),
        "config_stem": Path(args.config).stem,
        "config_path": str(Path(args.config).expanduser().resolve()),
        "output_dir": str(output_root.resolve()),
        "protocol": args.protocol,
        "backbone": backbone_label,
        "primary_backbone": str(cfg.global_model.primary_model),
        "secondary_backbone": cfg.global_model.secondary_model,
        "combine_mode": args.combine_mode,
        "combine_definition": _combine_definition(args.combine_mode),
        "global_tta_hflip": bool(cfg.global_model.tta_hflip),
        "global_tta_vflip": bool(cfg.global_model.tta_vflip),
        "preprocessing_dataset_modes": dict(cfg.preprocessing.dataset_modes),
        "b_values": b_values,
        "effective_b_values": b_values,
        "summary_table": summary_table.to_dict(orient="records"),
        "datasets": datasets_summary,
    }
    _write_json(output_root / "summary.json", summary)
    (output_root / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment_name": summary["experiment_name"],
                "config_path": summary["config_path"],
                "output_dir": summary["output_dir"],
                "backbone": summary["backbone"],
                "combine_mode": summary["combine_mode"],
                "datasets": sorted(datasets_summary.keys()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
