from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from .eval import pairwise_f1


def build_connectivity_from_pairs(
    n_nodes: int,
    pairs: list[tuple[int, int]] | None,
) -> csr_matrix | None:
    if not pairs:
        return None
    rows = np.empty(len(pairs) * 2, dtype=np.int32)
    cols = np.empty(len(pairs) * 2, dtype=np.int32)
    t = 0
    for i, j in pairs:
        rows[t], cols[t] = i, j
        rows[t + 1], cols[t + 1] = j, i
        t += 2
    data = np.ones(rows.shape[0], dtype=np.int8)
    return coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()


def cluster_with_agglomerative(
    sim01: np.ndarray,
    threshold: float,
    connectivity: csr_matrix | None = None,
) -> np.ndarray:
    dist = np.clip(1.0 - sim01, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=float(threshold),
        connectivity=connectivity,
    )
    return model.fit_predict(dist)


def tune_agglo_threshold(
    sim01: np.ndarray,
    labels_int: np.ndarray,
    grid: list[float],
    connectivity: csr_matrix | None = None,
    ari_tie_margin: float = 0.002,
) -> tuple[float, float]:
    best_ari = -1e9
    best_recall = -1e9
    best_n_clusters = 10**9
    best_thr = float(grid[0])
    for thr in grid:
        pred = cluster_with_agglomerative(sim01, threshold=float(thr), connectivity=connectivity)
        ari = adjusted_rand_score(labels_int, pred)
        _, recall, _ = pairwise_f1(labels_int, pred)
        n_clusters = int(np.unique(pred).shape[0])
        if (
            ari > best_ari + ari_tie_margin
            or (
                abs(ari - best_ari) <= ari_tie_margin
                and (recall > best_recall + 1e-12 or (abs(recall - best_recall) <= 1e-12 and n_clusters < best_n_clusters))
            )
        ):
            best_ari = float(ari)
            best_recall = float(recall)
            best_n_clusters = n_clusters
            best_thr = float(thr)
    return best_ari, best_thr
