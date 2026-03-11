from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from ..eval import pairwise_f1
from .selection import is_better_candidate


def cluster_with_connected_components(
    sim01: np.ndarray,
    threshold: float,
    connectivity: csr_matrix | None = None,
) -> np.ndarray:
    sim = np.asarray(sim01, dtype=np.float32)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"sim01 must be a square matrix, got shape={sim.shape}")

    n = int(sim.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int32)
    if n == 1:
        return np.array([0], dtype=np.int32)

    thr = float(threshold)
    if connectivity is not None:
        coo = connectivity.tocoo()
        keep_upper = coo.row < coo.col
        rows = coo.row[keep_upper]
        cols = coo.col[keep_upper]
    else:
        rows, cols = np.triu_indices(n, k=1)

    vals = sim[rows, cols]
    keep = np.isfinite(vals) & (vals >= thr)
    rows = rows[keep]
    cols = cols[keep]

    if rows.size == 0:
        return np.arange(n, dtype=np.int32)

    w = np.ones(rows.shape[0], dtype=np.int8)
    rr = np.concatenate([rows, cols]).astype(np.int32, copy=False)
    cc = np.concatenate([cols, rows]).astype(np.int32, copy=False)
    dd = np.concatenate([w, w]).astype(np.int8, copy=False)
    adj = coo_matrix((dd, (rr, cc)), shape=(n, n), dtype=np.int8).tocsr()

    _, labels = connected_components(adj, directed=False, return_labels=True)
    return labels.astype(np.int32, copy=False)


def tune_components_threshold(
    sim01: np.ndarray,
    labels_int: np.ndarray,
    grid: list[float],
    connectivity: csr_matrix | None = None,
    ari_tie_margin: float = 0.002,
) -> tuple[float, float]:
    if not grid:
        raise ValueError("clustering.components_threshold_grid must not be empty.")

    best_ari = -1e9
    best_recall = -1e9
    best_n_clusters = 10**9
    best_thr = float(grid[0])

    for thr in grid:
        pred = cluster_with_connected_components(sim01, threshold=float(thr), connectivity=connectivity)
        ari = adjusted_rand_score(labels_int, pred)
        _, recall, _ = pairwise_f1(labels_int, pred)
        n_clusters = int(np.unique(pred).shape[0])
        if is_better_candidate(
            ari=float(ari),
            recall=float(recall),
            n_clusters=int(n_clusters),
            best_ari=float(best_ari),
            best_recall=float(best_recall),
            best_n_clusters=int(best_n_clusters),
            ari_tie_margin=float(ari_tie_margin),
        ):
            best_ari = float(ari)
            best_recall = float(recall)
            best_n_clusters = int(n_clusters)
            best_thr = float(thr)

    return float(best_ari), float(best_thr)


__all__ = [
    "cluster_with_connected_components",
    "tune_components_threshold",
]
