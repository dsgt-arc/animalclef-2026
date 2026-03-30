#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import yaml
from torch.utils.data import DataLoader

from animalclef_pipeline.config import PipelineConfig, _update_dataclass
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
XFEAT_MODES = {
    "global",
    "global_xfeat_pairwise_rrf",
}


@dataclass
class XFeatSettings:
    enabled: bool = False
    mode: str = "global"
    source: str = "auto"
    repo_dir: str | None = None
    weights_path: str | None = None
    long_edge: int = 512
    square_pad: bool = True
    apply_global_tta: bool = False
    batch_size: int = 16
    num_workers: int = 4
    top_k: int = 256
    dense_multiscale: bool = True
    detection_threshold: float = 0.05
    knn_k: int = 300
    rrf_k: int = 60
    mnn_min_matches: int = 5
    mnn_min_cossim: float = 0.82
    pair_score_mode: str = "match_ratio"
    pair_batch_size: int = 1024
    pair_block_size: int = 256
    pair_similarity_chunk_size: int = 128


XFEAT_PAIR_SIMILARITY_MAX_ELEMENTS = 8_388_608


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit shortlist coverage with XFeat augmentation")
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
        default=None,
        choices=["similarity_fuse", "concat"],
        help="Optional override for dual-global combination mode.",
    )
    parser.add_argument(
        "--xfeat-repo-dir",
        type=str,
        default=None,
        help="Optional local checkout of verlab/accelerated_features for offline use.",
    )
    parser.add_argument(
        "--xfeat-weights-path",
        type=str,
        default=None,
        help="Optional local XFeat weights path.",
    )
    return parser.parse_args()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _use_identity_grouped_cv(cfg: PipelineConfig) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    return strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}


def _normalize_b_values(values: list[int], max_k: int) -> list[int]:
    out = sorted({max(1, min(int(v), int(max_k))) for v in values})
    if not out:
        out = [max(1, int(max_k))]
    return out


def _select_eval_frame(cfg: PipelineConfig, bundle, protocol: str) -> tuple[pd.DataFrame, dict[str, object]]:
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


def _directed_curve(is_positive: np.ndarray, positive_counts: np.ndarray) -> tuple[list[dict[str, object]], dict[str, object]]:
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

    k_values = sorted({10, 100, 300, is_positive.shape[1]})
    query_metrics: dict[str, object] = {
        "n_queries": n_queries,
        "n_queries_with_positive": eligible_queries,
        "query_with_positive_rate": float(eligible_queries / max(1, n_queries)),
        "total_directed_positives": total_directed_positives,
    }
    for k in k_values:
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


def _mode_definition(mode: str) -> str:
    mapping = {
        "global": "global shortlist only",
        "global_xfeat_pairwise_rrf": "reciprocal-rank fusion of the global shortlist and an all-pairs XFeat mutual-match shortlist",
    }
    return mapping.get(mode, mode)


def _summary_markdown(summary: dict[str, object]) -> str:
    xfeat = summary.get("xfeat") or {}
    lines = [
        f"# Shortlist Coverage Audit: {summary['experiment_name']}",
        "",
        f"- Global models: `{summary['backbone']}`",
        f"- Global combine mode: `{summary['combine_mode']}`",
        f"- Retrieval mode: `{summary['retrieval_mode']}`",
        f"- Retrieval definition: `{summary['retrieval_definition']}`",
        f"- Protocol: `{summary['protocol']}`",
        f"- Config: `{summary['config_path']}`",
        f"- Requested B values: `{summary['b_values']}`",
        f"- Global TTA: `hflip={summary['global_tta_hflip']}`, `vflip={summary['global_tta_vflip']}`",
        (
            f"- XFeat: `enabled={xfeat.get('enabled')}` `source={xfeat.get('source')}` "
            f"`top_k={xfeat.get('top_k')}` `knn_k={xfeat.get('knn_k')}` `long_edge={xfeat.get('long_edge')}` "
            f"`pair_score_mode={xfeat.get('pair_score_mode')}` `pair_batch_size={xfeat.get('pair_batch_size')}`"
        ),
    ]
    dataset_modes = summary.get("preprocessing_dataset_modes") or {}
    if dataset_modes:
        lines.append(f"- Dataset preprocessing: `{json.dumps(dataset_modes, sort_keys=True)}`")
    lines.extend([
        "",
        "| Dataset | Images | IDs | True pairs | mAP@10 | mAP@100 | mAP@300 | One-way R@10 | One-way R@20 | One-way R@50 | One-way R@100 | One-way R@300 | Mutual R@10 | Mutual R@20 | Mutual R@50 | Mutual R@100 | Mutual R@300 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in summary["summary_table"]:
        lines.append(
            "| "
            f"{row['dataset']} | {row['n_rows']} | {row['n_identities']} | {row['total_true_pairs']} | "
            f"{_fmt(row.get('map_at_10'))} | {_fmt(row.get('map_at_100'))} | {_fmt(row.get('map_at_300'))} | "
            f"{_fmt(row.get('one_way_pair_recall_at_10'))} | {_fmt(row.get('one_way_pair_recall_at_20'))} | "
            f"{_fmt(row.get('one_way_pair_recall_at_50'))} | {_fmt(row.get('one_way_pair_recall_at_100'))} | "
            f"{_fmt(row.get('one_way_pair_recall_at_300'))} | {_fmt(row.get('mutual_pair_recall_at_10'))} | "
            f"{_fmt(row.get('mutual_pair_recall_at_20'))} | {_fmt(row.get('mutual_pair_recall_at_50'))} | "
            f"{_fmt(row.get('mutual_pair_recall_at_100'))} | {_fmt(row.get('mutual_pair_recall_at_300'))} |"
        )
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
    # wildlife_tools.features.DeepFeatures returns a FeatureDataset wrapper.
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
    emb = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    emb_norm = np.zeros_like(emb, dtype=np.float32)
    if np.any(valid):
        emb_norm[valid] = emb[valid] / np.clip(norms[valid], 1e-12, None)
    cos = np.clip(emb_norm @ emb_norm.T, -1.0, 1.0).astype(np.float32)
    if not np.all(valid):
        invalid = ~valid
        cos[invalid, :] = -1.0
        cos[:, invalid] = -1.0
    np.fill_diagonal(cos, 1.0)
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
    cfg: PipelineConfig,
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


def _resize_long_edge_keep_aspect(image, *, long_edge: int):
    if long_edge <= 0:
        raise ValueError(f"long_edge must be > 0, got {long_edge}")
    _, h, w = TF.get_dimensions(image)
    current_long = max(int(h), int(w))
    if current_long == long_edge:
        return image
    scale = float(long_edge) / float(current_long)
    new_h = max(1, int(round(float(h) * scale)))
    new_w = max(1, int(round(float(w) * scale)))
    return TF.resize(image, [new_h, new_w], antialias=True)


def _resize_and_pad_square_keep_aspect(image, *, long_edge: int):
    resized = _resize_long_edge_keep_aspect(image, long_edge=long_edge)
    _, h, w = TF.get_dimensions(resized)
    pad_h = max(0, int(long_edge) - int(h))
    pad_w = max(0, int(long_edge) - int(w))
    if pad_h == 0 and pad_w == 0:
        return resized
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    return TF.pad(resized, [left, top, right, bottom], fill=0)


def _apply_flip(image, *, hflip: bool, vflip: bool):
    out = image
    if hflip:
        out = TF.hflip(out)
    if vflip:
        out = TF.vflip(out)
    return out


def _xfeat_tta_variants(cfg: PipelineConfig, settings: XFeatSettings) -> list[tuple[str, bool, bool]]:
    variants: list[tuple[str, bool, bool]] = [("base", False, False)]
    if not bool(settings.apply_global_tta):
        return variants
    if bool(cfg.global_model.tta_hflip):
        variants.append(("hflip", True, False))
    if bool(cfg.global_model.tta_vflip):
        variants.append(("vflip", False, True))
    if bool(cfg.global_model.tta_hflip) and bool(cfg.global_model.tta_vflip):
        variants.append(("hvflip", True, True))
    return variants


def _to_xfeat_tensor(image) -> torch.Tensor:
    if isinstance(image, torch.Tensor):
        tensor = image.detach()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 3 and tensor.shape[0] not in {1, 3} and tensor.shape[-1] in {1, 3}:
            tensor = tensor.permute(2, 0, 1)
        elif tensor.ndim != 3:
            raise ValueError(f"Unsupported tensor image shape for XFeat: {tuple(tensor.shape)}")
        tensor = tensor.to(torch.float32)
        if torch.isfinite(tensor).all():
            max_value = float(tensor.max().item())
            if max_value <= 1.0 + 1e-6:
                tensor = tensor * 255.0
        return tensor

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = arr[..., None]
        if arr.ndim != 3:
            raise ValueError(f"Unsupported ndarray image shape for XFeat: {arr.shape}")
        tensor = torch.from_numpy(arr)
        if tensor.shape[-1] in {1, 3}:
            tensor = tensor.permute(2, 0, 1)
        elif tensor.shape[0] not in {1, 3}:
            raise ValueError(f"Unsupported ndarray image channels for XFeat: {arr.shape}")
        tensor = tensor.to(torch.float32)
        if torch.isfinite(tensor).all():
            max_value = float(tensor.max().item())
            if max_value <= 1.0 + 1e-6:
                tensor = tensor * 255.0
        return tensor

    return TF.pil_to_tensor(image).to(torch.float32)


def _build_xfeat_transform(
    pre_transform: object | None,
    *,
    long_edge: int,
    square_pad: bool,
    hflip: bool,
    vflip: bool,
):
    ops: list[object] = []
    if pre_transform is not None:
        ops.append(pre_transform)
    if hflip or vflip:
        ops.append(T.Lambda(partial(_apply_flip, hflip=hflip, vflip=vflip)))
    if square_pad:
        ops.append(T.Lambda(partial(_resize_and_pad_square_keep_aspect, long_edge=long_edge)))
    else:
        ops.append(T.Lambda(partial(_resize_long_edge_keep_aspect, long_edge=long_edge)))
    ops.append(T.Lambda(_to_xfeat_tensor))
    return T.Compose(ops)


def _resolve_xfeat_source(settings: XFeatSettings) -> tuple[str, str | None, str | None]:
    repo_dir = settings.repo_dir or os.environ.get("XFEAT_REPO_DIR")
    weights_path = settings.weights_path or os.environ.get("XFEAT_WEIGHTS_PATH")
    source = str(settings.source).strip().lower()
    if source == "auto":
        source = "local_repo" if repo_dir else "torch_hub"
    return source, repo_dir, weights_path


def _load_xfeat_model(settings: XFeatSettings, runtime_device: str) -> tuple[object, dict[str, object]]:
    source, repo_dir, weights_path = _resolve_xfeat_source(settings)

    if source == "local_repo":
        if not repo_dir:
            raise ValueError("XFeat source 'local_repo' requires audit.xfeat.repo_dir or XFEAT_REPO_DIR")
        repo_path = Path(repo_dir).expanduser().resolve()
        if not repo_path.exists():
            raise FileNotFoundError(f"XFeat repo_dir does not exist: {repo_path}")
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))
        from modules.xfeat import XFeat  # type: ignore

        resolved_weights = Path(weights_path).expanduser().resolve() if weights_path else (repo_path / "weights" / "xfeat.pt")
        model = XFeat(
            weights=str(resolved_weights),
            top_k=int(settings.top_k),
            detection_threshold=float(settings.detection_threshold),
        )
    elif source == "torch_hub":
        hub_kwargs = {
            "pretrained": weights_path is None,
            "top_k": int(settings.top_k),
            "detection_threshold": float(settings.detection_threshold),
        }
        try:
            model = torch.hub.load(
                "verlab/accelerated_features",
                "XFeat",
                trust_repo=True,
                skip_validation=True,
                **hub_kwargs,
            )
        except TypeError:
            model = torch.hub.load("verlab/accelerated_features", "XFeat", **hub_kwargs)
        if weights_path:
            state = torch.load(Path(weights_path).expanduser().resolve(), map_location="cpu")
            if hasattr(model, "net"):
                model.net.load_state_dict(state)
            else:
                model.load_state_dict(state)
    else:
        raise ValueError(f"Unsupported XFeat source: {settings.source}")

    device_text = str(runtime_device).strip().lower()
    if device_text.startswith("cuda") and not torch.cuda.is_available():
        device_text = "cpu"
    device = torch.device(device_text or ("cuda" if torch.cuda.is_available() else "cpu"))

    if hasattr(model, "net"):
        model.net = model.net.to(device).eval()
    model = model.to(device)
    model.eval()
    model.dev = device
    return model, {
        "enabled": bool(settings.enabled),
        "source": source,
        "repo_dir": str(Path(repo_dir).expanduser().resolve()) if repo_dir else None,
        "weights_path": str(Path(weights_path).expanduser().resolve()) if weights_path else None,
        "device": str(device),
        "top_k": int(settings.top_k),
        "knn_k": int(settings.knn_k),
        "long_edge": int(settings.long_edge),
        "detection_threshold": float(settings.detection_threshold),
        "apply_global_tta": bool(settings.apply_global_tta),
        "dense_multiscale": bool(settings.dense_multiscale),
        "pair_score_mode": str(settings.pair_score_mode),
        "pair_batch_size": int(settings.pair_batch_size),
        "pair_block_size": int(settings.pair_block_size),
        "pair_similarity_chunk_size": int(settings.pair_similarity_chunk_size),
    }

def _extract_xfeat_dense_descriptors_for_pretransform(
    *,
    cfg: PipelineConfig,
    settings: XFeatSettings,
    model,
    meta_df,
    root: str,
    pre_transform: object | None,
    row_transform: object | None,
    keep_on_device: bool = True,
) -> tuple[list[torch.Tensor], dict[str, object]]:
    descriptor_views: list[torch.Tensor] = []
    variant_meta: list[dict[str, object]] = []

    for variant_name, hflip, vflip in _xfeat_tta_variants(cfg, settings):
        transform = _build_xfeat_transform(
            pre_transform,
            long_edge=int(settings.long_edge),
            square_pad=bool(settings.square_pad),
            hflip=hflip,
            vflip=vflip,
        )
        safe_workers = 0 if transform_uses_cuda(transform) else max(0, int(settings.num_workers))
        ds = make_image_dataset(
            meta_df,
            root=root,
            transform=transform,
            load_label=False,
            row_transform=row_transform,
        )
        loader = DataLoader(
            ds,
            batch_size=max(1, int(settings.batch_size)),
            shuffle=False,
            num_workers=safe_workers,
            pin_memory=bool(str(model.dev).startswith("cuda")) and safe_workers == 0,
        )

        descriptor_rows: list[torch.Tensor] = []

        for batch in loader:
            images = batch[0] if isinstance(batch, (tuple, list)) else batch
            images = images.to(model.dev, dtype=torch.float32, non_blocking=True)
            outputs = model.detectAndComputeDense(
                images,
                top_k=int(settings.top_k),
                multiscale=bool(settings.dense_multiscale),
            )
            descriptors = outputs.get("descriptors")
            if descriptors is None:
                raise RuntimeError("XFeat detectAndComputeDense did not return descriptors")
            if descriptors.ndim != 3:
                raise ValueError(f"Expected XFeat dense descriptors to be 3D, got shape={tuple(descriptors.shape)}")
            descriptor_rows.append(descriptors.detach())

        if not descriptor_rows:
            raise RuntimeError("XFeat did not return any dense descriptor rows")
        descriptor_view = torch.cat(descriptor_rows, dim=0).contiguous()
        if not keep_on_device:
            descriptor_view = descriptor_view.cpu()
        descriptor_views.append(descriptor_view)
        variant_meta.append(
            {
                "variant": variant_name,
                "hflip": bool(hflip),
                "vflip": bool(vflip),
                "n_rows": int(descriptor_view.shape[0]),
                "descriptor_count": int(descriptor_view.shape[1]),
                "descriptor_dim": int(descriptor_view.shape[2]),
                "num_workers_used": int(safe_workers),
                "device": str(descriptor_view.device),
            }
        )

    return descriptor_views, {
        "tta_variants": variant_meta,
        "n_tta_variants": int(len(variant_meta)),
    }


def _count_xfeat_matches_batch(
    feats1: torch.Tensor,
    feats2: torch.Tensor,
    *,
    min_cossim: float,
    similarity_chunk_size: int,
) -> torch.Tensor:
    if feats1.ndim != 3 or feats2.ndim != 3:
        raise ValueError(
            f"Expected dense descriptor batches with shape (B, K, D), got {tuple(feats1.shape)} and {tuple(feats2.shape)}"
        )
    if feats1.shape[0] != feats2.shape[0] or feats1.shape[2] != feats2.shape[2]:
        raise ValueError(
            "XFeat descriptor batch mismatch: "
            f"{tuple(feats1.shape)} vs {tuple(feats2.shape)}"
        )

    batch_size = int(feats1.shape[0])
    left_count = int(feats1.shape[1])
    right_count = int(feats2.shape[1])
    chunk_size = max(1, min(int(similarity_chunk_size), max(left_count, right_count)))
    device = feats1.device
    dtype = feats1.dtype

    best12_scores = torch.full((batch_size, left_count), float("-inf"), device=device, dtype=dtype)
    best12_idx = torch.zeros((batch_size, left_count), device=device, dtype=torch.long)
    for right_start in range(0, right_count, chunk_size):
        right_end = min(right_count, right_start + chunk_size)
        sims = torch.bmm(feats1, feats2[:, right_start:right_end, :].transpose(1, 2))
        local_scores, local_idx = sims.max(dim=-1)
        better = local_scores > best12_scores
        best12_scores = torch.where(better, local_scores, best12_scores)
        best12_idx = torch.where(better, local_idx + int(right_start), best12_idx)

    feats2_t = feats2.transpose(1, 2)
    best21_scores = torch.full((batch_size, right_count), float("-inf"), device=device, dtype=dtype)
    best21_idx = torch.zeros((batch_size, right_count), device=device, dtype=torch.long)
    for left_start in range(0, left_count, chunk_size):
        left_end = min(left_count, left_start + chunk_size)
        sims = torch.bmm(feats1[:, left_start:left_end, :], feats2_t)
        local_scores, local_idx = sims.max(dim=1)
        better = local_scores > best21_scores
        best21_scores = torch.where(better, local_scores, best21_scores)
        best21_idx = torch.where(better, local_idx + int(left_start), best21_idx)

    idx0 = torch.arange(left_count, device=device, dtype=torch.long).unsqueeze(0)
    mutual = torch.gather(best21_idx, 1, best12_idx) == idx0
    if min_cossim > 0:
        mutual = mutual & (best12_scores > float(min_cossim))
    return mutual.sum(dim=1)


def _pair_blocks(n_items: int, block_size: int):
    for i_start in range(0, n_items, block_size):
        i_end = min(n_items, i_start + block_size)
        for j_start in range(i_start, n_items, block_size):
            j_end = min(n_items, j_start + block_size)
            yield i_start, i_end, j_start, j_end


def _xfeat_pair_scores_from_counts(
    counts: torch.Tensor,
    *,
    descriptor_count: int,
    mode: str,
) -> torch.Tensor:
    if mode == "match_count":
        return counts.to(torch.float32)
    if mode == "match_ratio":
        return counts.to(torch.float32) / float(max(1, descriptor_count))
    raise ValueError(f"Unsupported XFeat pair_score_mode: {mode}")


def _compute_xfeat_pairwise_similarity_from_descriptors(
    descriptors: torch.Tensor,
    *,
    settings: XFeatSettings,
) -> tuple[np.ndarray, dict[str, object]]:
    desc = descriptors
    if desc.ndim != 3:
        raise ValueError(f"Expected descriptor tensor with shape (N, K, D), got {tuple(desc.shape)}")
    if not desc.is_cuda and torch.cuda.is_available():
        desc = desc.to(torch.device("cuda"), non_blocking=True)
    desc = desc.to(torch.float32)

    n_items = int(desc.shape[0])
    descriptor_count = int(desc.shape[1])
    score_matrix = np.zeros((n_items, n_items), dtype=np.float32)
    np.fill_diagonal(score_matrix, 1.0)

    block_size = max(1, int(settings.pair_block_size))
    requested_batch_size = max(1, int(settings.pair_batch_size))
    similarity_chunk_size = max(1, int(settings.pair_similarity_chunk_size))
    max_batch_from_similarity = max(
        1,
        int(XFEAT_PAIR_SIMILARITY_MAX_ELEMENTS // max(1, descriptor_count * similarity_chunk_size)),
    )
    batch_size = max(1, min(requested_batch_size, max_batch_from_similarity))
    pairs_scored = 0

    with torch.inference_mode():
        for i_start, i_end, j_start, j_end in _pair_blocks(n_items, block_size):
            if i_start == j_start:
                ii, jj = np.triu_indices(i_end - i_start, k=1)
                left = ii + i_start
                right = jj + j_start
            else:
                left = np.repeat(np.arange(i_start, i_end, dtype=np.int32), j_end - j_start)
                right = np.tile(np.arange(j_start, j_end, dtype=np.int32), i_end - i_start)

            if left.size == 0:
                continue

            for offset in range(0, int(left.size), batch_size):
                chunk_end = min(int(left.size), offset + batch_size)
                left_chunk = left[offset:chunk_end]
                right_chunk = right[offset:chunk_end]
                left_idx = torch.as_tensor(left_chunk, device=desc.device, dtype=torch.long)
                right_idx = torch.as_tensor(right_chunk, device=desc.device, dtype=torch.long)
                counts = _count_xfeat_matches_batch(
                    desc.index_select(0, left_idx),
                    desc.index_select(0, right_idx),
                    min_cossim=float(settings.mnn_min_cossim),
                    similarity_chunk_size=similarity_chunk_size,
                )
                scores = _xfeat_pair_scores_from_counts(
                    counts,
                    descriptor_count=descriptor_count,
                    mode=str(settings.pair_score_mode),
                ).detach().cpu().numpy()
                score_matrix[left_chunk, right_chunk] = scores
                score_matrix[right_chunk, left_chunk] = scores
                pairs_scored += int(scores.shape[0])

    tri_upper = np.triu_indices(n_items, k=1)
    tri_scores = score_matrix[tri_upper]
    return score_matrix, {
        "n_items": int(n_items),
        "pairs_scored": int(pairs_scored),
        "total_pairs": int(n_items * max(0, n_items - 1) // 2),
        "descriptor_count": descriptor_count,
        "descriptor_dim": int(desc.shape[2]),
        "pair_score_mode": str(settings.pair_score_mode),
        "pair_batch_size_requested": int(requested_batch_size),
        "pair_batch_size_effective": int(batch_size),
        "pair_block_size": int(block_size),
        "pair_similarity_chunk_size": int(similarity_chunk_size),
        "pair_similarity_max_elements": int(XFEAT_PAIR_SIMILARITY_MAX_ELEMENTS),
        "min_cossim": float(settings.mnn_min_cossim),
        "score_min": float(np.min(tri_scores)) if tri_scores.size else None,
        "score_max": float(np.max(tri_scores)) if tri_scores.size else None,
        "score_mean": float(np.mean(tri_scores)) if tri_scores.size else None,
        "score_nonzero_rate": float(np.mean(tri_scores > 0)) if tri_scores.size else None,
    }


def compute_xfeat_similarity(
    *,
    cfg: PipelineConfig,
    settings: XFeatSettings,
    dataset_name: str,
    meta_df,
    root: str,
    view_modes: list[str],
    pool_method: str,
    row_transform: object | None,
    keep_descriptor_bank: bool,
) -> tuple[np.ndarray, list[torch.Tensor | None] | None, dict[str, object]]:
    _ = keep_descriptor_bank
    model, model_meta = _load_xfeat_model(settings, runtime_device=cfg.runtime.device)
    view_sims: list[np.ndarray] = []
    view_meta: list[dict[str, object]] = []

    for idx, mode in enumerate(view_modes):
        view_tf = build_pre_transform_for_mode(
            cfg.preprocessing,
            mode,
            runtime_device=cfg.runtime.device,
            dataset_name=dataset_name,
        )
        descriptor_variants, meta = _extract_xfeat_dense_descriptors_for_pretransform(
            cfg=cfg,
            settings=settings,
            model=model,
            meta_df=meta_df,
            root=root,
            pre_transform=view_tf,
            row_transform=row_transform,
            keep_on_device=bool(str(model.dev).startswith("cuda")),
        )

        variant_sims: list[np.ndarray] = []
        variant_pair_meta: list[dict[str, object]] = []
        for variant_name, desc_tensor in zip(
            [row["variant"] for row in meta["tta_variants"]],
            descriptor_variants,
        ):
            sim, pair_meta = _compute_xfeat_pairwise_similarity_from_descriptors(
                desc_tensor,
                settings=settings,
            )
            variant_sims.append(sim)
            variant_pair_meta.append({
                "variant": variant_name,
                **pair_meta,
            })
            del desc_tensor

        if len(variant_sims) == 1:
            pooled_variant = variant_sims[0]
        else:
            pooled_variant = np.mean(np.stack(variant_sims, axis=0), axis=0, dtype=np.float32)

        view_sims.append(pooled_variant.astype(np.float32, copy=False))
        view_meta.append(
            {
                "view_mode": mode,
                **meta,
                "pairwise_variants": variant_pair_meta,
            }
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

    return pooled.astype(np.float32), None, {
        **model_meta,
        "views": view_meta,
        "view_pool": pool_method,
    }


def _topk_from_score_matrix(score_matrix: np.ndarray, *, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_items = int(score_matrix.shape[0])
    k_eff = max(1, min(int(k), max(1, n_items - 1)))
    top_idx = np.argpartition(-score_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
    top_scores = np.take_along_axis(score_matrix, top_idx, axis=1)
    order = np.argsort(-top_scores, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1).astype(np.int32, copy=False)
    top_scores = np.take_along_axis(top_scores, order, axis=1).astype(np.float32, copy=False)
    return top_idx, top_scores


def _rrf_score_matrix_from_knn(
    knn_indices: np.ndarray,
    *,
    n_items: int,
    rrf_k: int,
    allowed_pair_keys: set[int] | None = None,
) -> np.ndarray:
    score = np.zeros((n_items, n_items), dtype=np.float32)
    rows = np.arange(n_items, dtype=np.int64)
    allowed_keys_array = None if allowed_pair_keys is None else np.asarray(sorted(allowed_pair_keys), dtype=np.int64)
    for rank in range(int(knn_indices.shape[1])):
        nbrs = np.asarray(knn_indices[:, rank], dtype=np.int64)
        if allowed_keys_array is not None:
            low = np.minimum(rows, nbrs)
            high = np.maximum(rows, nbrs)
            keys = low * np.int64(n_items) + high
            keep = np.isin(keys, allowed_keys_array, assume_unique=False)
            if not np.any(keep):
                continue
            score[rows[keep], nbrs[keep]] += np.float32(1.0 / (int(rrf_k) + rank + 1))
        else:
            score[rows, nbrs] += np.float32(1.0 / (int(rrf_k) + rank + 1))
    np.fill_diagonal(score, -np.inf)
    return score


def _count_xfeat_mnn_matches(
    desc_a: torch.Tensor | None,
    desc_b: torch.Tensor | None,
    *,
    model,
    min_cossim: float,
) -> int:
    if desc_a is None or desc_b is None:
        return 0
    if desc_a.numel() == 0 or desc_b.numel() == 0:
        return 0
    with torch.inference_mode():
        idx0, _ = model.match(
            desc_a.to(model.dev, dtype=torch.float32, non_blocking=True),
            desc_b.to(model.dev, dtype=torch.float32, non_blocking=True),
            min_cossim=float(min_cossim),
        )
    return int(idx0.numel())


def _gate_xfeat_pairs_by_mnn(
    *,
    xfeat_knn_indices: np.ndarray,
    global_knn_indices: np.ndarray | None,
    descriptor_bank: list[torch.Tensor | None],
    label_ids: np.ndarray,
    settings: XFeatSettings,
    runtime_device: str,
) -> tuple[set[int], pd.DataFrame, dict[str, object]]:
    n_items = int(len(label_ids))
    xfeat_pairs = np.asarray(build_pairs_from_knn(xfeat_knn_indices, mutual=False), dtype=np.int32)
    if xfeat_pairs.size == 0:
        return set(), pd.DataFrame(), {"pairs_checked": 0, "pairs_kept": 0}

    global_pair_keys: set[int] = set()
    if global_knn_indices is not None:
        global_pairs = np.asarray(build_pairs_from_knn(global_knn_indices, mutual=False), dtype=np.int32)
        global_pair_keys = set(_pair_keys(global_pairs, n_items).tolist())

    model, model_meta = _load_xfeat_model(settings, runtime_device=runtime_device)
    del model_meta
    rows: list[dict[str, object]] = []
    allowed_pair_keys: set[int] = set()
    checked = 0
    kept = 0

    pair_keys = _pair_keys(xfeat_pairs, n_items)
    for (i, j), key in zip(xfeat_pairs.tolist(), pair_keys.tolist()):
        overlaps_global = int(key) in global_pair_keys
        true_pair = bool(label_ids[i] == label_ids[j])
        if overlaps_global:
            allowed_pair_keys.add(int(key))
            rows.append(
                {
                    "index_a": int(i),
                    "index_b": int(j),
                    "true_pair": true_pair,
                    "overlaps_global": True,
                    "mnn_matches": None,
                    "keep": True,
                }
            )
            continue

        checked += 1
        mnn_matches = _count_xfeat_mnn_matches(
            descriptor_bank[i],
            descriptor_bank[j],
            model=model,
            min_cossim=float(settings.mnn_min_cossim),
        )
        keep = int(mnn_matches) >= int(settings.mnn_min_matches)
        if keep:
            kept += 1
            allowed_pair_keys.add(int(key))
        rows.append(
            {
                "index_a": int(i),
                "index_b": int(j),
                "true_pair": true_pair,
                "overlaps_global": False,
                "mnn_matches": int(mnn_matches),
                "keep": bool(keep),
            }
        )

    return allowed_pair_keys, pd.DataFrame(rows), {
        "pairs_checked": int(checked),
        "pairs_kept": int(kept),
        "mnn_min_matches": int(settings.mnn_min_matches),
        "mnn_min_cossim": float(settings.mnn_min_cossim),
    }


def _build_union_rrf_knn(
    *,
    global_knn_indices: np.ndarray,
    xfeat_knn_indices: np.ndarray,
    n_items: int,
    settings: XFeatSettings,
    final_k: int,
    allowed_xfeat_pair_keys: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    score = _rrf_score_matrix_from_knn(
        global_knn_indices,
        n_items=n_items,
        rrf_k=int(settings.rrf_k),
        allowed_pair_keys=None,
    )
    score += _rrf_score_matrix_from_knn(
        xfeat_knn_indices,
        n_items=n_items,
        rrf_k=int(settings.rrf_k),
        allowed_pair_keys=allowed_xfeat_pair_keys,
    )
    np.fill_diagonal(score, -np.inf)
    return _topk_from_score_matrix(score, k=final_k)


def _pair_stats_at_b(knn_indices: np.ndarray | None, *, b: int, n_items: int, true_pair_key_set: set[int]) -> dict[str, object] | None:
    if knn_indices is None:
        return None
    b_eff = min(int(b), int(knn_indices.shape[1]))
    pairs = np.asarray(build_pairs_from_knn(knn_indices[:, :b_eff], mutual=False), dtype=np.int32)
    if pairs.size == 0:
        return {
            "b_effective": int(b_eff),
            "n_pairs": 0,
            "n_true_pairs": 0,
            "pair_keys": [],
        }
    keys = _pair_keys(pairs, n_items)
    key_set = set(keys.tolist())
    true_hits = int(sum(1 for key in key_set if key in true_pair_key_set))
    return {
        "b_effective": int(b_eff),
        "n_pairs": int(pairs.shape[0]),
        "n_true_pairs": int(true_hits),
        "pair_keys": sorted(key_set),
    }


def _compute_complementarity_metrics(
    *,
    global_knn_indices: np.ndarray | None,
    xfeat_knn_indices: np.ndarray | None,
    final_knn_indices: np.ndarray,
    b: int,
    n_items: int,
    true_pair_keys: np.ndarray,
    gate_meta: dict[str, object] | None = None,
) -> dict[str, object]:
    true_pair_key_set = set(np.asarray(true_pair_keys, dtype=np.int64).tolist())
    global_stats = _pair_stats_at_b(global_knn_indices, b=b, n_items=n_items, true_pair_key_set=true_pair_key_set)
    xfeat_stats = _pair_stats_at_b(xfeat_knn_indices, b=b, n_items=n_items, true_pair_key_set=true_pair_key_set)
    final_stats = _pair_stats_at_b(final_knn_indices, b=b, n_items=n_items, true_pair_key_set=true_pair_key_set)

    out: dict[str, object] = {
        "b_effective": int(final_stats["b_effective"]) if final_stats else int(b),
        "total_true_pairs": int(len(true_pair_key_set)),
        "global": global_stats,
        "xfeat": xfeat_stats,
        "final": final_stats,
    }
    if global_stats is not None and final_stats is not None:
        global_keys = set(global_stats["pair_keys"])
        final_keys = set(final_stats["pair_keys"])
        new_keys = final_keys - global_keys
        out["new_pairs_vs_global"] = int(len(new_keys))
        out["new_true_pairs_vs_global"] = int(sum(1 for key in new_keys if key in true_pair_key_set))
        out["new_pair_precision_vs_global"] = (
            float(out["new_true_pairs_vs_global"] / max(1, out["new_pairs_vs_global"]))
            if out["new_pairs_vs_global"]
            else None
        )
    if gate_meta:
        out["gate"] = gate_meta
    return out


def _default_xfeat_settings() -> XFeatSettings:
    return XFeatSettings()


def _parse_xfeat_settings(raw: dict[str, object] | None, *, repo_override: str | None, weights_override: str | None) -> XFeatSettings:
    settings = _default_xfeat_settings()
    raw = dict(raw or {})
    for key, value in raw.items():
        if hasattr(settings, key):
            setattr(settings, key, value)
    if repo_override:
        settings.repo_dir = repo_override
    if weights_override:
        settings.weights_path = weights_override
    settings.mode = str(settings.mode).strip().lower()
    if settings.mode not in XFEAT_MODES:
        raise ValueError(f"Unsupported audit.xfeat.mode: {settings.mode}")
    settings.source = str(settings.source).strip().lower()
    if settings.source not in {"auto", "torch_hub", "local_repo"}:
        raise ValueError(f"Unsupported audit.xfeat.source: {settings.source}")
    if settings.mode != "global":
        settings.enabled = True
    settings.apply_global_tta = bool(settings.apply_global_tta)
    settings.top_k = int(settings.top_k)
    settings.knn_k = int(settings.knn_k)
    settings.long_edge = int(settings.long_edge)
    settings.batch_size = int(settings.batch_size)
    settings.num_workers = int(settings.num_workers)
    settings.rrf_k = int(settings.rrf_k)
    settings.dense_multiscale = bool(settings.dense_multiscale)
    settings.detection_threshold = float(settings.detection_threshold)
    settings.mnn_min_matches = int(settings.mnn_min_matches)
    settings.mnn_min_cossim = float(settings.mnn_min_cossim)
    settings.pair_score_mode = str(settings.pair_score_mode).strip().lower()
    if settings.pair_score_mode not in {"match_ratio", "match_count"}:
        raise ValueError(f"Unsupported audit.xfeat.pair_score_mode: {settings.pair_score_mode}")
    settings.pair_batch_size = int(settings.pair_batch_size)
    settings.pair_block_size = int(settings.pair_block_size)
    settings.pair_similarity_chunk_size = int(settings.pair_similarity_chunk_size)
    return settings


def _load_pipeline_and_audit(
    path: str | Path,
    *,
    combine_mode_override: str | None,
    repo_override: str | None,
    weights_override: str | None,
) -> tuple[PipelineConfig, str, XFeatSettings]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    audit = dict(raw.pop("audit", {}) or {})

    translated = dict(raw)
    if "global" in translated and "global_" not in translated:
        translated["global_"] = translated.pop("global")

    cfg = PipelineConfig()
    _update_dataclass(cfg, translated)

    if cfg.runtime.device == "cuda":
        try:
            if not torch.cuda.is_available():
                cfg.runtime.device = "cpu"
        except Exception:
            cfg.runtime.device = "cpu"

    cfg.resolve_paths()
    cfg.validate()

    combine_mode = str(combine_mode_override or audit.get("combine_mode", "similarity_fuse")).strip().lower()
    if combine_mode not in {"similarity_fuse", "concat"}:
        raise ValueError(f"Unsupported audit combine_mode: {combine_mode}")

    xfeat_settings = _parse_xfeat_settings(
        audit.get("xfeat"),
        repo_override=repo_override,
        weights_override=weights_override,
    )
    return cfg, combine_mode, xfeat_settings


def main() -> None:
    args = parse_args()
    cfg, combine_mode, xfeat_settings = _load_pipeline_and_audit(
        args.config,
        combine_mode_override=args.combine_mode,
        repo_override=args.xfeat_repo_dir,
        weights_override=args.xfeat_weights_path,
    )
    set_seed(cfg.experiment.seed)

    output_root = Path(args.output_dir).expanduser() if args.output_dir else Path(cfg.logging.save_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_obj, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
    if not bundles:
        raise RuntimeError("No datasets selected. Check config.data.datasets")

    global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
    max_k = max(int(cfg.retrieval.k), int(xfeat_settings.knn_k), max(int(v) for v in args.b_values))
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

        timings: dict[str, float] = {}
        combine_metadata: dict[str, object] | None = None
        rerank_metadata: dict[str, object] | None = None
        global_knn_indices: np.ndarray | None = None
        global_knn_scores: np.ndarray | None = None
        xfeat_knn_indices: np.ndarray | None = None
        xfeat_knn_scores: np.ndarray | None = None
        xfeat_metadata: dict[str, object] | None = None
        gate_meta: dict[str, object] | None = None

        if xfeat_settings.mode in {"global", "global_xfeat_pairwise_rrf"}:
            t0 = time.perf_counter()
            raw_similarity, combine_metadata = run_embedding_with_mode(
                cfg=cfg,
                dataset_name=dataset_name,
                meta_df=eval_df,
                root=dataset_obj.root,
                pipes=global_pipes,
                view_modes=view_modes,
                pool_method=pool_method,
                combine_mode=combine_mode,
                row_transform=global_row_transform,
            )
            timings["global_embedding_sec"] = float(time.perf_counter() - t0)
            t1 = time.perf_counter()
            similarity, rerank_metadata = apply_retrieval_rerank(raw_similarity, cfg.retrieval.rerank)
            timings["global_rerank_sec"] = float(time.perf_counter() - t1)
            t2 = time.perf_counter()
            global_knn_indices, global_knn_scores = build_knn_from_similarity(similarity, k=max_k)
            timings["global_knn_sec"] = float(time.perf_counter() - t2)

        if bool(xfeat_settings.enabled):
            t3 = time.perf_counter()
            xfeat_similarity, _, xfeat_metadata = compute_xfeat_similarity(
                cfg=cfg,
                settings=xfeat_settings,
                dataset_name=dataset_name,
                meta_df=eval_df,
                root=dataset_obj.root,
                view_modes=view_modes,
                pool_method=pool_method,
                row_transform=global_row_transform,
                keep_descriptor_bank=False,
            )
            timings["xfeat_pairwise_sec"] = float(time.perf_counter() - t3)
            t4 = time.perf_counter()
            xfeat_knn_indices, xfeat_knn_scores = build_knn_from_similarity(
                xfeat_similarity,
                k=max(int(xfeat_settings.knn_k), max_k),
            )
            timings["xfeat_knn_sec"] = float(time.perf_counter() - t4)

        if xfeat_settings.mode == "global":
            if global_knn_indices is None or global_knn_scores is None:
                raise RuntimeError("Global retrieval mode requested but no global shortlist was built")
            final_knn_indices = global_knn_indices
            final_knn_scores = global_knn_scores
        elif xfeat_settings.mode == "global_xfeat_pairwise_rrf":
            if global_knn_indices is None or xfeat_knn_indices is None:
                raise RuntimeError("Pairwise RRF mode requires both global and XFeat shortlists")
            t5 = time.perf_counter()
            final_knn_indices, final_knn_scores = _build_union_rrf_knn(
                global_knn_indices=global_knn_indices[:, :max_k],
                xfeat_knn_indices=xfeat_knn_indices[:, :max_k],
                n_items=len(eval_df),
                settings=xfeat_settings,
                final_k=max_k,
                allowed_xfeat_pair_keys=None,
            )
            timings["union_rrf_sec"] = float(time.perf_counter() - t5)
        else:
            raise RuntimeError(f"Unhandled XFeat mode: {xfeat_settings.mode}")

        np.save(dataset_dir / "knn_indices.npy", final_knn_indices)
        np.save(dataset_dir / "knn_scores.npy", final_knn_scores)

        is_positive = label_ids[final_knn_indices] == label_ids[:, None]
        directed_curve, query_metrics = _directed_curve(is_positive, per_query_positive_counts)
        directed_curve_df = pd.DataFrame(directed_curve)
        directed_curve_df.to_csv(dataset_dir / "directed_pr_curve.csv", index=False)

        shortlist_rows, shortlist_pair_sets = _shortlist_metrics(
            knn_indices=final_knn_indices,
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

        complementarity = _compute_complementarity_metrics(
            global_knn_indices=global_knn_indices[:, :max_k] if global_knn_indices is not None else None,
            xfeat_knn_indices=xfeat_knn_indices[:, :max_k] if xfeat_knn_indices is not None else None,
            final_knn_indices=final_knn_indices[:, :max_k],
            b=max_b,
            n_items=len(eval_df),
            true_pair_keys=true_pair_keys,
            gate_meta=gate_meta,
        )

        query_payload = dict(query_metrics)
        _write_json(dataset_dir / "query_metrics.json", query_payload)
        _write_json(dataset_dir / "retrieval_diagnostics.json", {
            "dataset": dataset_name,
            "retrieval_mode": xfeat_settings.mode,
            "retrieval_definition": _mode_definition(xfeat_settings.mode),
            "timings_sec": timings,
            "view_modes": view_modes,
            "view_pool": pool_method,
            "global_combine_mode": combine_mode,
            "global_combine_metadata": combine_metadata,
            "global_rerank_metadata": rerank_metadata,
            "xfeat_metadata": xfeat_metadata,
            "complementarity": complementarity,
        })

        row: dict[str, object] = {
            "dataset": dataset_name,
            "n_rows": int(len(eval_df)),
            "n_identities": int(eval_df["identity"].nunique()),
            "total_true_pairs": int(true_pairs.shape[0]),
            "map_at_10": query_metrics.get("map_at_10"),
            "map_at_100": query_metrics.get("map_at_100"),
            "map_at_300": query_metrics.get("map_at_300"),
            "mean_query_recall_at_10": query_metrics.get("mean_query_recall_at_10"),
            "mean_query_recall_at_100": query_metrics.get("mean_query_recall_at_100"),
            "mean_query_recall_at_300": query_metrics.get("mean_query_recall_at_300"),
        }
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
            "complementarity": complementarity,
            "timings_sec": timings,
            "artifacts": {
                "knn_indices": str(dataset_dir / "knn_indices.npy"),
                "knn_scores": str(dataset_dir / "knn_scores.npy"),
                "directed_pr_curve_csv": str(dataset_dir / "directed_pr_curve.csv"),
                "shortlist_pair_metrics_csv": str(dataset_dir / "shortlist_pair_metrics.csv"),
                "query_metrics_json": str(dataset_dir / "query_metrics.json"),
                "retrieval_diagnostics_json": str(dataset_dir / "retrieval_diagnostics.json"),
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
        "combine_mode": combine_mode,
        "combine_definition": _combine_definition(combine_mode),
        "retrieval_mode": xfeat_settings.mode,
        "retrieval_definition": _mode_definition(xfeat_settings.mode),
        "global_tta_hflip": bool(cfg.global_model.tta_hflip),
        "global_tta_vflip": bool(cfg.global_model.tta_vflip),
        "preprocessing_dataset_modes": dict(cfg.preprocessing.dataset_modes),
        "xfeat": {
            "enabled": bool(xfeat_settings.enabled),
            "source": _resolve_xfeat_source(xfeat_settings)[0],
            "top_k": int(xfeat_settings.top_k),
            "knn_k": int(xfeat_settings.knn_k),
            "long_edge": int(xfeat_settings.long_edge),
            "square_pad": bool(xfeat_settings.square_pad),
            "apply_global_tta": bool(xfeat_settings.apply_global_tta),
            "dense_multiscale": bool(xfeat_settings.dense_multiscale),
            "rrf_k": int(xfeat_settings.rrf_k),
            "mnn_min_cossim": float(xfeat_settings.mnn_min_cossim),
            "pair_score_mode": str(xfeat_settings.pair_score_mode),
            "pair_batch_size": int(xfeat_settings.pair_batch_size),
            "pair_similarity_chunk_size": int(xfeat_settings.pair_similarity_chunk_size),
            "pair_block_size": int(xfeat_settings.pair_block_size),
        },
        "b_values": b_values,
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
                "retrieval_mode": summary["retrieval_mode"],
                "datasets": sorted(datasets_summary.keys()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
