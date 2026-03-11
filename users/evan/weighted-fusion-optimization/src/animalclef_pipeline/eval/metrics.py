from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import adjusted_rand_score


def pairwise_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    _, true_inv = np.unique(y_true, return_inverse=True)
    _, pred_inv = np.unique(y_pred, return_inverse=True)
    # Build contingency table via np.add.at (avoids scipy dependency)
    n_true = true_inv.max() + 1
    n_pred = pred_inv.max() + 1
    contingency = np.zeros((n_true, n_pred), dtype=np.int64)
    np.add.at(contingency, (true_inv, pred_inv), 1)
    # Pair counts from contingency table: C(n,2) = n*(n-1)/2
    tp = (contingency * (contingency - 1) // 2).sum()
    row_sums = contingency.sum(axis=1)
    col_sums = contingency.sum(axis=0)
    sum_comb_rows = (row_sums * (row_sums - 1) // 2).sum()
    sum_comb_cols = (col_sums * (col_sums - 1) // 2).sum()
    fn = sum_comb_rows - tp
    fp = sum_comb_cols - tp
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return float(precision), float(recall), float(f1)


def bcubed_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n > 5000:
        warnings.warn(
            "bcubed_f1 called with n > 5000; metric computation may be slow for very large partitions.",
            stacklevel=2,
        )
    _, true_inv = np.unique(y_true, return_inverse=True)
    _, pred_inv = np.unique(y_pred, return_inverse=True)
    n_true = true_inv.max() + 1
    n_pred = pred_inv.max() + 1
    contingency = np.zeros((n_true, n_pred), dtype=np.int64)
    np.add.at(contingency, (true_inv, pred_inv), 1)
    row_sums = contingency.sum(axis=1)  # true cluster sizes
    col_sums = contingency.sum(axis=0)  # pred cluster sizes
    # BCubed precision = (1/n) * sum_{t,p} C[t,p]^2 / col_sum[p]
    # BCubed recall    = (1/n) * sum_{t,p} C[t,p]^2 / row_sum[t]
    col_sums_safe = np.where(col_sums > 0, col_sums, 1)
    row_sums_safe = np.where(row_sums > 0, row_sums, 1)
    p = float((contingency ** 2 / col_sums_safe[np.newaxis, :]).sum() / n)
    r = float((contingency ** 2 / row_sums_safe[:, np.newaxis]).sum() / n)
    f1 = 2 * p * r / max(1e-12, p + r)
    return p, r, f1


def recall_at_k(knn_indices: np.ndarray, labels: np.ndarray, k: int) -> float:
    """For each query image, does top-K contain at least one true mate?

    Notes:
    - Self-matches (neighbor index equal to the query index) do not count.
    - Queries with no possible mate in `labels` (singleton identities) are
      excluded from the denominator, following common retrieval practice.
    """
    knn_indices = np.asarray(knn_indices)
    labels = np.asarray(labels)

    if knn_indices.ndim != 2:
        raise ValueError(f"knn_indices must be 2D, got shape {knn_indices.shape}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels.shape}")
    if knn_indices.shape[0] != labels.shape[0]:
        raise ValueError(
            "knn_indices and labels must have the same first dimension, got "
            f"{knn_indices.shape[0]} vs {labels.shape[0]}"
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    n = int(labels.shape[0])
    if n == 0 or knn_indices.shape[1] == 0:
        return 0.0

    k_eff = min(int(k), int(knn_indices.shape[1]))
    topk = knn_indices[:, :k_eff]

    _, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    has_mate = counts[inv] > 1
    if not np.any(has_mate):
        return 0.0

    valid = (topk >= 0) & (topk < n)
    safe_topk = np.clip(topk, 0, max(0, n - 1))
    same_label = labels[safe_topk] == labels[:, np.newaxis]
    not_self = safe_topk != np.arange(n)[:, np.newaxis]
    hits = np.any(valid & same_label & not_self, axis=1)
    return float(np.mean(hits[has_mate]))


def singleton_rate(labels: np.ndarray) -> float:
    """Fraction of predicted clusters that are singletons (size == 1)."""
    y = np.asarray(labels)
    if y.size == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    return float(np.mean(counts == 1))


def cluster_size_stats(labels: np.ndarray, top_k: int = 10) -> dict[str, float | int | list[int]]:
    """Cluster-size diagnostics for debugging split-heavy predictions."""
    y = np.asarray(labels)
    if y.size == 0:
        return {
            "n_clusters": 0,
            "n_singleton_clusters": 0,
            "singleton_rate": 0.0,
            "cluster_size_min": 0.0,
            "cluster_size_median": 0.0,
            "cluster_size_max": 0.0,
            "cluster_size_top10": [],
        }

    _, counts = np.unique(y, return_counts=True)
    counts = np.asarray(counts, dtype=np.int64)
    top_n = max(0, int(top_k))
    top_sizes = counts[np.argsort(counts)[::-1]][:top_n].astype(int).tolist()
    n_clusters = int(counts.shape[0])
    n_singletons = int(np.sum(counts == 1))
    return {
        "n_clusters": n_clusters,
        "n_singleton_clusters": n_singletons,
        "singleton_rate": float(n_singletons / max(1, n_clusters)),
        "cluster_size_min": float(np.min(counts)),
        "cluster_size_median": float(np.median(counts)),
        "cluster_size_max": float(np.max(counts)),
        "cluster_size_top10": top_sizes,
    }


def merge_split_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(f"y_true and y_pred must have same length, got {y_true.shape[0]} vs {y_pred.shape[0]}")
    if y_true.size == 0:
        return {
            "n_true_clusters": 0.0,
            "n_pred_clusters": 0.0,
            "n_true_clusters_split": 0.0,
            "n_pred_clusters_merged": 0.0,
            "split_rate": 0.0,
            "merge_rate": 0.0,
            "mean_pred_clusters_per_true": 0.0,
            "mean_true_clusters_per_pred": 0.0,
        }

    true_ids, true_inv = np.unique(y_true, return_inverse=True)
    pred_ids, pred_inv = np.unique(y_pred, return_inverse=True)
    contingency = np.zeros((true_ids.size, pred_ids.size), dtype=np.int32)
    np.add.at(contingency, (true_inv, pred_inv), 1)

    pred_per_true = np.sum(contingency > 0, axis=1)
    true_per_pred = np.sum(contingency > 0, axis=0)
    n_true_split = int(np.sum(pred_per_true > 1))
    n_pred_merged = int(np.sum(true_per_pred > 1))

    return {
        "n_true_clusters": float(true_ids.size),
        "n_pred_clusters": float(pred_ids.size),
        "n_true_clusters_split": float(n_true_split),
        "n_pred_clusters_merged": float(n_pred_merged),
        "split_rate": float(n_true_split / max(1, true_ids.size)),
        "merge_rate": float(n_pred_merged / max(1, pred_ids.size)),
        "mean_pred_clusters_per_true": float(np.mean(pred_per_true)),
        "mean_true_clusters_per_pred": float(np.mean(true_per_pred)),
    }


def clustering_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ari = float(adjusted_rand_score(y_true, y_pred))
    p_pair, r_pair, f1_pair = pairwise_f1(y_true, y_pred)
    p_b3, r_b3, f1_b3 = bcubed_f1(y_true, y_pred)
    out = {
        "ari": ari,
        "pairwise_precision": float(p_pair),
        "pairwise_recall": float(r_pair),
        "pairwise_f1": float(f1_pair),
        "bcubed_precision": float(p_b3),
        "bcubed_recall": float(r_b3),
        "bcubed_f1": float(f1_b3),
    }
    size_stats = cluster_size_stats(y_pred)
    out.update(
        {
            "pred_n_clusters": float(size_stats["n_clusters"]),
            "pred_n_singleton_clusters": float(size_stats["n_singleton_clusters"]),
            "pred_singleton_rate": float(size_stats["singleton_rate"]),
            "pred_cluster_size_min": float(size_stats["cluster_size_min"]),
            "pred_cluster_size_median": float(size_stats["cluster_size_median"]),
            "pred_cluster_size_max": float(size_stats["cluster_size_max"]),
        }
    )
    out.update(merge_split_diagnostics(y_true, y_pred))
    return out


__all__ = [
    "pairwise_f1",
    "bcubed_f1",
    "recall_at_k",
    "singleton_rate",
    "cluster_size_stats",
    "merge_split_diagnostics",
    "clustering_metrics",
]
