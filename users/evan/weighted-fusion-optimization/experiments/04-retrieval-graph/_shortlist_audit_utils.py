from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from animalclef_pipeline.dataset_split import prepare_dataset_split
from animalclef_pipeline.shortlist.mutual import build_pairs_from_knn


DEFAULT_B_VALUES = [10, 20, 50, 100, 300]


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, set):
        items = [_json_ready(item) for item in value]
        try:
            return sorted(items)
        except TypeError:
            return items
    return value


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2) + "\n", encoding="utf-8")


def use_identity_grouped_cv(cfg) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    return strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}


def normalize_b_values(values: list[int], max_k: int) -> list[int]:
    out = sorted({max(1, min(int(v), int(max_k))) for v in values})
    return out or [max(1, int(max_k))]


def select_eval_frame(cfg, bundle, protocol: str) -> tuple[pd.DataFrame, dict[str, object]]:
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
            use_identity_cv=use_identity_grouped_cv(cfg),
        )
        eval_df = split_state.val_df.copy()
        split_info = dict(split_state.split_info)
    split_info["protocol"] = protocol
    return eval_df, split_info


def build_true_pair_array(label_ids: np.ndarray) -> np.ndarray:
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


def pair_keys(pairs: np.ndarray, n_items: int) -> np.ndarray:
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    return arr[:, 0] * np.int64(n_items) + arr[:, 1]


def average_precision_at_k(rel: np.ndarray, positive_counts: np.ndarray) -> float | None:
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


def directed_curve(is_positive: np.ndarray, positive_counts: np.ndarray) -> tuple[list[dict[str, object]], dict[str, object]]:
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
            float(np.mean(hits[eligible_mask] / positive_counts[eligible_mask])) if eligible_queries > 0 else None
        )
        query_metrics[f"map_at_{k_eff}"] = (
            average_precision_at_k(is_positive[eligible_mask, :k_eff], positive_counts[eligible_mask])
            if eligible_queries > 0
            else None
        )

    return curve, query_metrics


def shortlist_metrics(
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
            keys = pair_keys(pairs, n_items)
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


def missing_pairs_frame(
    *,
    true_pairs: np.ndarray,
    covered_pairs: np.ndarray,
    n_items: int,
    image_ids: np.ndarray,
    identities: np.ndarray,
) -> pd.DataFrame:
    true_keys = pair_keys(true_pairs, n_items)
    covered_key_set = set(pair_keys(covered_pairs, n_items).tolist())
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


def true_pair_subset_frame(
    *,
    true_pairs: np.ndarray,
    selected_pair_keys: set[int],
    n_items: int,
    image_ids: np.ndarray,
    identities: np.ndarray,
) -> pd.DataFrame:
    true_keys = pair_keys(true_pairs, n_items)
    keep_mask = np.asarray([int(key) in selected_pair_keys for key in true_keys], dtype=bool)
    selected = true_pairs[keep_mask]
    if selected.size == 0:
        return pd.DataFrame(columns=["index_a", "index_b", "image_id_a", "image_id_b", "identity"])
    return pd.DataFrame(
        {
            "index_a": selected[:, 0],
            "index_b": selected[:, 1],
            "image_id_a": image_ids[selected[:, 0]],
            "image_id_b": image_ids[selected[:, 1]],
            "identity": identities[selected[:, 0]],
        }
    )


def plot_directed_pr_curve(curve_df: pd.DataFrame, output_path: Path, dataset_name: str, b_markers: list[int], title_prefix: str) -> None:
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
    ax.set_title(f"{dataset_name}: {title_prefix} Directed Precision-Recall")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_shortlist_pair_pr(metrics_df: pd.DataFrame, output_path: Path, dataset_name: str, title_prefix: str) -> None:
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
    ax.set_title(f"{dataset_name}: {title_prefix} Same-ID Pair PR")
    ax.set_xlabel("Pair Recall")
    ax.set_ylabel("Pair Precision")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def evaluate_knn_variant(
    *,
    variant_name: str,
    dataset_dir: Path,
    dataset_name: str,
    knn_indices: np.ndarray,
    knn_scores: np.ndarray,
    b_values: list[int],
    label_ids: np.ndarray,
    image_ids: np.ndarray,
    identities: np.ndarray,
    per_query_positive_counts: np.ndarray,
    true_pairs: np.ndarray,
    true_pair_keys_arr: np.ndarray,
) -> dict[str, object]:
    prefix = str(variant_name).strip().lower().replace(" ", "_")
    np.save(dataset_dir / f"{prefix}_knn_indices.npy", knn_indices)
    np.save(dataset_dir / f"{prefix}_knn_scores.npy", knn_scores)

    is_positive = label_ids[knn_indices] == label_ids[:, None]
    curve, query_metrics = directed_curve(is_positive, per_query_positive_counts)
    curve_df = pd.DataFrame(curve)
    curve_df.to_csv(dataset_dir / f"{prefix}_directed_pr_curve.csv", index=False)

    shortlist_rows, shortlist_pair_sets = shortlist_metrics(
        knn_indices=knn_indices,
        true_pair_keys=true_pair_keys_arr,
        n_items=len(label_ids),
        b_values=b_values,
    )
    shortlist_df = pd.DataFrame(shortlist_rows)
    shortlist_df.to_csv(dataset_dir / f"{prefix}_shortlist_pair_metrics.csv", index=False)

    max_b = max(int(row["b_effective"]) for row in shortlist_rows)
    missing_one_way = missing_pairs_frame(
        true_pairs=true_pairs,
        covered_pairs=shortlist_pair_sets[max_b]["one_way"],
        n_items=len(label_ids),
        image_ids=image_ids,
        identities=identities,
    )
    missing_mutual = missing_pairs_frame(
        true_pairs=true_pairs,
        covered_pairs=shortlist_pair_sets[max_b]["mutual"],
        n_items=len(label_ids),
        image_ids=image_ids,
        identities=identities,
    )
    missing_one_way.to_csv(dataset_dir / f"{prefix}_missing_true_pairs_one_way_b{max_b:03d}.csv", index=False)
    missing_mutual.to_csv(dataset_dir / f"{prefix}_missing_true_pairs_mutual_b{max_b:03d}.csv", index=False)

    plot_directed_pr_curve(curve_df, dataset_dir / f"{prefix}_directed_pr_curve.png", dataset_name, b_values, variant_name)
    plot_shortlist_pair_pr(shortlist_df, dataset_dir / f"{prefix}_shortlist_pair_pr_curve.png", dataset_name, variant_name)

    write_json(dataset_dir / f"{prefix}_query_metrics.json", dict(query_metrics))
    return {
        "variant": variant_name,
        "query_metrics": dict(query_metrics),
        "shortlist_rows": shortlist_rows,
        "shortlist_pair_sets": shortlist_pair_sets,
        "artifacts": {
            "knn_indices": str(dataset_dir / f"{prefix}_knn_indices.npy"),
            "knn_scores": str(dataset_dir / f"{prefix}_knn_scores.npy"),
            "directed_pr_curve_csv": str(dataset_dir / f"{prefix}_directed_pr_curve.csv"),
            "shortlist_pair_metrics_csv": str(dataset_dir / f"{prefix}_shortlist_pair_metrics.csv"),
            "query_metrics_json": str(dataset_dir / f"{prefix}_query_metrics.json"),
            "directed_pr_curve_png": str(dataset_dir / f"{prefix}_directed_pr_curve.png"),
            "shortlist_pair_pr_curve_png": str(dataset_dir / f"{prefix}_shortlist_pair_pr_curve.png"),
            "missing_true_pairs_one_way": str(dataset_dir / f"{prefix}_missing_true_pairs_one_way_b{max_b:03d}.csv"),
            "missing_true_pairs_mutual": str(dataset_dir / f"{prefix}_missing_true_pairs_mutual_b{max_b:03d}.csv"),
        },
        "max_b": int(max_b),
    }


def metrics_at_b(result: dict[str, object], b: int) -> dict[str, object]:
    q = dict(result.get("query_metrics") or {})
    shortlist_rows = result.get("shortlist_rows") or []
    b_eff = min(int(b), max(int(row["b_effective"]) for row in shortlist_rows))
    metric_row = next(row for row in shortlist_rows if int(row["b_effective"]) == b_eff)
    return {
        "b_effective": int(b_eff),
        "map": q.get(f"map_at_{b_eff}"),
        "mean_query_recall": q.get(f"mean_query_recall_at_{b_eff}"),
        "one_way_pair_recall": metric_row.get("one_way_pair_recall"),
        "one_way_pair_precision": metric_row.get("one_way_pair_precision"),
        "mutual_pair_recall": metric_row.get("mutual_pair_recall"),
        "mutual_pair_precision": metric_row.get("mutual_pair_precision"),
    }


def fmt_metric(value: object) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
