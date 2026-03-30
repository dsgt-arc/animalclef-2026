#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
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
DEFAULT_QE_ALPHAS = [2.0]
DEFAULT_QE_TOPNS = [5]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit shortlist coverage with alpha query expansion")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output override; defaults to logging.save_dir in the config.",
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
    parser.add_argument(
        "--qe-alphas",
        type=float,
        nargs="+",
        default=DEFAULT_QE_ALPHAS,
        help="Alpha values for alpha query expansion. Default: 2.0",
    )
    parser.add_argument(
        "--qe-topns",
        type=int,
        nargs="+",
        default=DEFAULT_QE_TOPNS,
        help="Top-N neighbors to average into each query. Default: 5",
    )
    parser.add_argument(
        "--qe-min-top1-score",
        type=float,
        default=None,
        help="Optional score threshold in [0, 1]. Queries with baseline top-1 score below this are left unexpanded.",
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


def _normalize_qe_topns(values: list[int], max_k: int) -> list[int]:
    out = sorted({max(1, min(int(v), int(max_k))) for v in values})
    if not out:
        out = [max(1, int(max_k))]
    return out


def _normalize_qe_alphas(values: list[float]) -> list[float]:
    out = sorted({float(v) for v in values})
    if any(v < 0.0 for v in out):
        raise ValueError(f"qe_alphas must be non-negative, got {out}")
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

    with tempfile.TemporaryDirectory(prefix="ac-alphaqe-audit-") as tmpdir:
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
    variant_label: str,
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
    ax.set_title(f"{dataset_name}: {variant_label} directed precision-recall")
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
    variant_label: str,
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
    ax.set_title(f"{dataset_name}: {variant_label} same-ID pair PR by shortlist budget")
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


def _variant_label(spec: dict[str, object]) -> str:
    if spec["variant_type"] == "baseline":
        return "baseline"
    label = f"alphaqe(a={spec['qe_alpha']}, n={spec['qe_topn']})"
    if spec.get("qe_min_top1_score") is not None:
        label += f", min_top1={spec['qe_min_top1_score']}"
    return label


def _summary_markdown(summary: dict[str, object]) -> str:
    effective_b_values = [int(b) for b in summary.get("effective_b_values") or summary["b_values"]]
    lines = [
        f"# Alpha Query Expansion Audit: {summary['experiment_name']}",
        "",
        f"- Global models: `{summary['backbone']}`",
        f"- Combine mode: `{summary['combine_mode']}`",
        f"- Combine definition: `{summary['combine_definition']}`",
        f"- Protocol: `{summary['protocol']}`",
        f"- Config: `{summary['config_path']}`",
        f"- Requested B values: `{summary['b_values']}`",
        f"- Effective B values: `{effective_b_values}`",
        f"- QE alphas: `{summary['qe_alphas']}`",
        f"- QE top-N values: `{summary['qe_topns']}`",
        f"- QE min top-1 score: `{summary['qe_min_top1_score']}`",
        f"- Global TTA: `hflip={summary['global_tta_hflip']}`, `vflip={summary['global_tta_vflip']}`",
    ]
    dataset_modes = summary.get("preprocessing_dataset_modes") or {}
    if dataset_modes:
        lines.append(f"- Dataset preprocessing: `{json.dumps(dataset_modes, sort_keys=True)}`")

    header = ["Dataset", "Variant", "Expanded q-rate"]
    header.extend(f"ΔR@{b}" for b in effective_b_values)
    header.extend(f"R@{b}" for b in effective_b_values)
    header.extend(f"MR@{b}" for b in effective_b_values)
    align = ["---", "---", "---:"]
    align.extend("---:" for _ in range(len(header) - 3))
    lines.extend([
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ])
    for row in summary["summary_table"]:
        values = [
            str(row["dataset"]),
            str(row["variant_label"]),
            _fmt(row.get("qe_expanded_query_rate")),
        ]
        values.extend(_fmt(row.get(f"delta_one_way_pair_recall_at_{b}")) for b in effective_b_values)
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


def _l2_normalize_rows(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.clip(norms, 1e-12, None)


def _cosine_similarity(query_emb: np.ndarray, db_emb: np.ndarray | None = None) -> np.ndarray:
    if db_emb is None:
        db_emb = query_emb
    q_norm = _l2_normalize_rows(query_emb)
    d_norm = _l2_normalize_rows(db_emb)
    return np.clip(q_norm @ d_norm.T, -1.0, 1.0).astype(np.float32)


def _similarity_from_embeddings(query_emb: np.ndarray, db_emb: np.ndarray | None = None) -> np.ndarray:
    return cosine_to_01(_cosine_similarity(query_emb, db_emb)).astype(np.float32)


def _extract_view_bundles(
    *,
    cfg,
    dataset_name: str,
    meta_df,
    root: str,
    pipes,
    view_modes: list[str],
    row_transform: object | None = None,
) -> list[dict[str, object]]:
    bundles: list[dict[str, object]] = []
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
        bundles.append(
            {
                "view_mode": mode,
                "group_order": list(group_order),
                "embeddings": {name: np.asarray(emb, dtype=np.float32) for name, emb in embeddings.items()},
            }
        )
    if not bundles:
        raise RuntimeError(
            f"No global embedding views computed for dataset '{dataset_name}' and modes={view_modes}."
        )
    return bundles


def _combine_similarity_from_group_embeddings(
    *,
    group_order: list[str],
    query_embeddings: dict[str, np.ndarray],
    db_embeddings: dict[str, np.ndarray],
    combine_mode: str,
) -> np.ndarray:
    if not group_order:
        raise RuntimeError("No global embedding groups available for combination")

    if combine_mode == "similarity_fuse" or len(group_order) == 1:
        per_model = [
            _similarity_from_embeddings(query_embeddings[name], db_embeddings[name])
            for name in group_order
        ]
        return np.mean(np.stack(per_model, axis=0), axis=0, dtype=np.float32).astype(np.float32)

    if combine_mode == "concat":
        query_concat = np.concatenate([query_embeddings[name] for name in group_order], axis=1).astype(np.float32, copy=False)
        db_concat = np.concatenate([db_embeddings[name] for name in group_order], axis=1).astype(np.float32, copy=False)
        return _similarity_from_embeddings(query_concat, db_concat)

    raise ValueError(f"Unsupported combine_mode: {combine_mode}")


def _combine_similarity_from_view_bundles(
    *,
    view_bundles: list[dict[str, object]],
    pool_method: str,
    combine_mode: str,
    query_view_bundles: list[dict[str, object]] | None = None,
) -> np.ndarray:
    if query_view_bundles is not None and len(query_view_bundles) != len(view_bundles):
        raise ValueError("query_view_bundles must align with view_bundles")

    view_sims: list[np.ndarray] = []
    for idx, db_bundle in enumerate(view_bundles):
        query_bundle = db_bundle if query_view_bundles is None else query_view_bundles[idx]
        if list(query_bundle["group_order"]) != list(db_bundle["group_order"]):
            raise ValueError("Query and database group orders do not match")
        view_sims.append(
            _combine_similarity_from_group_embeddings(
                group_order=list(db_bundle["group_order"]),
                query_embeddings=query_bundle["embeddings"],
                db_embeddings=db_bundle["embeddings"],
                combine_mode=combine_mode,
            )
        )

    if len(view_sims) == 1:
        return view_sims[0]
    stack = np.stack(view_sims, axis=0)
    if pool_method == "average":
        return np.mean(stack, axis=0, dtype=np.float32).astype(np.float32)
    if pool_method == "max":
        return np.max(stack, axis=0).astype(np.float32)
    raise RuntimeError(f"Unhandled multiview pool method: {pool_method}")


def _build_combine_metadata(view_bundles: list[dict[str, object]], combine_mode: str) -> dict[str, object]:
    return {
        "combine_mode": combine_mode,
        "combine_definition": _combine_definition(combine_mode),
        "views": [
            {
                "view_mode": bundle["view_mode"],
                "global_models": list(bundle["group_order"]),
                "embedding_dims": {
                    name: int(np.asarray(bundle["embeddings"][name]).shape[1])
                    for name in bundle["group_order"]
                },
            }
            for bundle in view_bundles
        ],
    }


def _compute_qe_weights(top_scores: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    raw_cos = np.clip((2.0 * np.asarray(top_scores, dtype=np.float32)) - 1.0, 0.0, None)
    if float(alpha) == 0.0:
        weights = np.ones_like(raw_cos, dtype=np.float32)
    else:
        weights = np.power(raw_cos, float(alpha)).astype(np.float32)
    return weights, raw_cos.astype(np.float32)


def _expand_query_view_bundles(
    *,
    view_bundles: list[dict[str, object]],
    base_knn_indices: np.ndarray,
    base_knn_scores: np.ndarray,
    alpha: float,
    topn: int,
    min_top1_score: float | None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    n_queries = int(base_knn_indices.shape[0])
    if base_knn_indices.shape[1] == 0:
        raise ValueError("Need at least one baseline neighbor to perform query expansion")

    topn_eff = min(int(topn), int(base_knn_indices.shape[1]))
    neighbor_indices = base_knn_indices[:, :topn_eff]
    neighbor_scores = base_knn_scores[:, :topn_eff]
    weights, raw_cos = _compute_qe_weights(neighbor_scores, alpha)
    top1_scores = np.asarray(base_knn_scores[:, 0], dtype=np.float32)

    expand_mask = np.ones((n_queries,), dtype=bool)
    if min_top1_score is not None:
        expand_mask = top1_scores >= float(min_top1_score)

    expanded_bundles: list[dict[str, object]] = []
    for bundle in view_bundles:
        expanded_embeddings: dict[str, np.ndarray] = {}
        for name in bundle["group_order"]:
            db_norm = _l2_normalize_rows(np.asarray(bundle["embeddings"][name], dtype=np.float32))
            expanded = db_norm.copy()
            if topn_eff > 0 and np.any(expand_mask):
                neighbor_emb = db_norm[neighbor_indices]
                combined = db_norm + np.sum(weights[..., None] * neighbor_emb, axis=1)
                denom = 1.0 + np.sum(weights, axis=1, keepdims=True)
                candidate = _l2_normalize_rows(combined / np.clip(denom, 1e-12, None))
                expanded[expand_mask] = candidate[expand_mask]
            expanded_embeddings[name] = expanded.astype(np.float32)
        expanded_bundles.append(
            {
                "view_mode": bundle["view_mode"],
                "group_order": list(bundle["group_order"]),
                "embeddings": expanded_embeddings,
            }
        )

    metadata = {
        "method": "alpha_query_expansion",
        "alpha": float(alpha),
        "topn_requested": int(topn),
        "topn_effective": int(topn_eff),
        "min_top1_score": None if min_top1_score is None else float(min_top1_score),
        "expanded_query_count": int(np.sum(expand_mask)),
        "expanded_query_rate": float(np.mean(expand_mask.astype(np.float32))),
        "top1_score_min": float(np.min(top1_scores)) if top1_scores.size else None,
        "top1_score_mean": float(np.mean(top1_scores)) if top1_scores.size else None,
        "top1_score_max": float(np.max(top1_scores)) if top1_scores.size else None,
        "weighting_similarity": "baseline cosine similarity derived from sim01 and clamped at zero",
        "neighbor_score_stats": {
            "raw_cos_min": float(np.min(raw_cos)) if raw_cos.size else None,
            "raw_cos_mean": float(np.mean(raw_cos)) if raw_cos.size else None,
            "raw_cos_max": float(np.max(raw_cos)) if raw_cos.size else None,
        },
    }
    return expanded_bundles, metadata


def _variant_key(alpha: float, topn: int, min_top1_score: float | None) -> str:
    def _float_tag(value: float) -> str:
        return f"{value:.2f}".replace("-", "m").replace(".", "p")

    key = f"alphaqe-a{_float_tag(alpha)}-n{int(topn)}"
    if min_top1_score is not None:
        key += f"-min{_float_tag(min_top1_score)}"
    return key


def _build_variant_specs(args: argparse.Namespace, qe_alphas: list[float], qe_topns: list[int]) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = [
        {
            "variant_key": "baseline",
            "variant_type": "baseline",
            "qe_alpha": None,
            "qe_topn": None,
            "qe_min_top1_score": None,
            "variant_order": 0,
        }
    ]
    order = 1
    for alpha, topn in itertools.product(qe_alphas, qe_topns):
        specs.append(
            {
                "variant_key": _variant_key(alpha, topn, args.qe_min_top1_score),
                "variant_type": "alphaqe",
                "qe_alpha": float(alpha),
                "qe_topn": int(topn),
                "qe_min_top1_score": None if args.qe_min_top1_score is None else float(args.qe_min_top1_score),
                "variant_order": order,
            }
        )
        order += 1
    for spec in specs:
        spec["variant_label"] = _variant_label(spec)
    return specs


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg.validate()
    set_seed(cfg.experiment.seed)

    rerank_method = str(cfg.retrieval.rerank.method).strip().lower()
    if rerank_method != "none":
        raise ValueError(
            "This experiment-local alpha-QE audit currently supports retrieval.rerank.method=none only. "
            f"Got method={cfg.retrieval.rerank.method!r}."
        )
    if args.qe_min_top1_score is not None and not (0.0 <= float(args.qe_min_top1_score) <= 1.0):
        raise ValueError("--qe-min-top1-score must be in [0, 1]")

    output_root = Path(args.output_dir).expanduser() if args.output_dir else Path(cfg.logging.save_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_obj, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
    if not bundles:
        raise RuntimeError("No datasets selected. Check config.data.datasets")

    global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
    max_k = max(
        int(cfg.retrieval.k),
        max(int(v) for v in args.b_values),
        max(int(v) for v in args.qe_topns),
    )
    b_values = _normalize_b_values(args.b_values, max_k=max_k)
    qe_topns = _normalize_qe_topns(args.qe_topns, max_k=max_k)
    qe_alphas = _normalize_qe_alphas(args.qe_alphas)
    variant_specs = _build_variant_specs(args, qe_alphas, qe_topns)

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

        view_bundles = _extract_view_bundles(
            cfg=cfg,
            dataset_name=dataset_name,
            meta_df=eval_df,
            root=dataset_obj.root,
            pipes=global_pipes,
            view_modes=view_modes,
            row_transform=global_row_transform,
        )
        combine_metadata = _build_combine_metadata(view_bundles, args.combine_mode)
        baseline_raw_similarity = _combine_similarity_from_view_bundles(
            view_bundles=view_bundles,
            pool_method=pool_method,
            combine_mode=args.combine_mode,
        )
        expansion_knn_indices, expansion_knn_scores = build_knn_from_similarity(baseline_raw_similarity, k=max_k)
        np.save(dataset_dir / "baseline_expansion_knn_indices.npy", expansion_knn_indices)
        np.save(dataset_dir / "baseline_expansion_knn_scores.npy", expansion_knn_scores)

        dataset_variant_rows: list[dict[str, object]] = []
        dataset_variants: dict[str, object] = {}
        baseline_row: dict[str, object] | None = None

        for spec in variant_specs:
            variant_dir = dataset_dir / str(spec["variant_key"])
            variant_dir.mkdir(parents=True, exist_ok=True)

            if spec["variant_type"] == "baseline":
                variant_raw_similarity = baseline_raw_similarity
                qe_metadata = {
                    "method": "none",
                    "expanded_query_count": 0,
                    "expanded_query_rate": 0.0,
                }
            else:
                expanded_view_bundles, qe_metadata = _expand_query_view_bundles(
                    view_bundles=view_bundles,
                    base_knn_indices=expansion_knn_indices,
                    base_knn_scores=expansion_knn_scores,
                    alpha=float(spec["qe_alpha"]),
                    topn=int(spec["qe_topn"]),
                    min_top1_score=spec["qe_min_top1_score"],
                )
                variant_raw_similarity = _combine_similarity_from_view_bundles(
                    view_bundles=view_bundles,
                    pool_method=pool_method,
                    combine_mode=args.combine_mode,
                    query_view_bundles=expanded_view_bundles,
                )

            variant_similarity, rerank_metadata = apply_retrieval_rerank(variant_raw_similarity, cfg.retrieval.rerank)
            knn_indices, knn_scores = build_knn_from_similarity(variant_similarity, k=max_k)
            np.save(variant_dir / "knn_indices.npy", knn_indices)
            np.save(variant_dir / "knn_scores.npy", knn_scores)

            is_positive = label_ids[knn_indices] == label_ids[:, None]
            directed_curve_rows, query_metrics = _directed_curve(
                is_positive,
                per_query_positive_counts,
                report_b_values=b_values,
            )
            directed_curve_df = pd.DataFrame(directed_curve_rows)
            directed_curve_df.to_csv(variant_dir / "directed_pr_curve.csv", index=False)

            shortlist_rows, shortlist_pair_sets = _shortlist_metrics(
                knn_indices=knn_indices,
                true_pair_keys=true_pair_keys,
                n_items=len(eval_df),
                b_values=b_values,
            )
            shortlist_df = pd.DataFrame(shortlist_rows)
            shortlist_df.to_csv(variant_dir / "shortlist_pair_metrics.csv", index=False)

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
            missing_one_way.to_csv(variant_dir / f"missing_true_pairs_one_way_b{max_b:03d}.csv", index=False)
            missing_mutual.to_csv(variant_dir / f"missing_true_pairs_mutual_b{max_b:03d}.csv", index=False)

            _plot_directed_pr_curve(
                directed_curve_df,
                variant_dir / "directed_pr_curve.png",
                dataset_name,
                str(spec["variant_label"]),
                b_markers=b_values,
            )
            _plot_shortlist_pair_pr(
                shortlist_df,
                variant_dir / "shortlist_pair_pr_curve.png",
                dataset_name,
                str(spec["variant_label"]),
            )

            query_payload = dict(query_metrics)
            _write_json(variant_dir / "query_metrics.json", query_payload)
            _write_json(variant_dir / "query_expansion_metadata.json", dict(qe_metadata))

            row: dict[str, object] = {
                "dataset": dataset_name,
                "variant": str(spec["variant_key"]),
                "variant_label": str(spec["variant_label"]),
                "variant_type": str(spec["variant_type"]),
                "variant_order": int(spec["variant_order"]),
                "qe_alpha": spec["qe_alpha"],
                "qe_topn_requested": spec["qe_topn"],
                "qe_topn_effective": qe_metadata.get("topn_effective"),
                "qe_min_top1_score": spec["qe_min_top1_score"],
                "qe_expanded_query_count": qe_metadata.get("expanded_query_count", 0),
                "qe_expanded_query_rate": qe_metadata.get("expanded_query_rate", 0.0),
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

            dataset_variant_rows.append(row)
            if spec["variant_type"] == "baseline":
                baseline_row = row

            dataset_variants[str(spec["variant_key"])] = {
                "variant": str(spec["variant_key"]),
                "variant_label": str(spec["variant_label"]),
                "variant_type": str(spec["variant_type"]),
                "query_expansion_metadata": qe_metadata,
                "rerank_metadata": rerank_metadata,
                "query_metrics": query_payload,
                "shortlist_pair_metrics": shortlist_rows,
                "artifacts": {
                    "knn_indices": str(variant_dir / "knn_indices.npy"),
                    "knn_scores": str(variant_dir / "knn_scores.npy"),
                    "directed_pr_curve_csv": str(variant_dir / "directed_pr_curve.csv"),
                    "shortlist_pair_metrics_csv": str(variant_dir / "shortlist_pair_metrics.csv"),
                    "query_metrics_json": str(variant_dir / "query_metrics.json"),
                    "query_expansion_metadata_json": str(variant_dir / "query_expansion_metadata.json"),
                    "directed_pr_curve_png": str(variant_dir / "directed_pr_curve.png"),
                    "shortlist_pair_pr_curve_png": str(variant_dir / "shortlist_pair_pr_curve.png"),
                    "missing_true_pairs_one_way": str(variant_dir / f"missing_true_pairs_one_way_b{max_b:03d}.csv"),
                    "missing_true_pairs_mutual": str(variant_dir / f"missing_true_pairs_mutual_b{max_b:03d}.csv"),
                },
            }

        if baseline_row is None:
            raise RuntimeError(f"Missing baseline row for dataset {dataset_name}")

        for row in dataset_variant_rows:
            for b in b_values:
                b_eff = min(int(b), max_k)
                baseline_value = baseline_row.get(f"one_way_pair_recall_at_{b_eff}")
                current_value = row.get(f"one_way_pair_recall_at_{b_eff}")
                if baseline_value is None or current_value is None:
                    continue
                row[f"delta_one_way_pair_recall_at_{b_eff}"] = float(current_value) - float(baseline_value)

        dataset_variant_rows.sort(key=lambda item: (str(item["dataset"]), int(item["variant_order"])))
        summary_rows.extend(dataset_variant_rows)
        datasets_summary[dataset_name] = {
            "dataset": dataset_name,
            "split_info": split_info,
            "view_modes": view_modes,
            "view_pool": pool_method,
            "combine_metadata": combine_metadata,
            "expansion_source_artifacts": {
                "baseline_expansion_knn_indices": str(dataset_dir / "baseline_expansion_knn_indices.npy"),
                "baseline_expansion_knn_scores": str(dataset_dir / "baseline_expansion_knn_scores.npy"),
            },
            "variants": dataset_variants,
        }

    summary_table = pd.DataFrame(summary_rows).sort_values(["dataset", "variant_order"])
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
        "qe_alphas": qe_alphas,
        "qe_topns": qe_topns,
        "qe_min_top1_score": args.qe_min_top1_score,
        "variant_specs": variant_specs,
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
                "qe_alphas": summary["qe_alphas"],
                "qe_topns": summary["qe_topns"],
                "datasets": sorted(datasets_summary.keys()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
