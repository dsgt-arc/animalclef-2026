from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score

from ..eval import pairwise_f1
from .selection import is_better_candidate


def _edges_from_connectivity(
    sim01: np.ndarray,
    connectivity: csr_matrix | None,
    min_edge_weight: float,
) -> tuple[list[tuple[int, int]], list[float]]:
    n = sim01.shape[0]
    if n <= 1:
        return [], []

    min_w = float(min_edge_weight)
    if connectivity is not None:
        coo = connectivity.tocoo()
        keep_upper = coo.row < coo.col
        rows = coo.row[keep_upper]
        cols = coo.col[keep_upper]
        weights = np.clip(sim01[rows, cols], 0.0, 1.0).astype(np.float32)
    else:
        rows, cols = np.triu_indices(n, k=1)
        weights = np.clip(sim01[rows, cols], 0.0, 1.0).astype(np.float32)

    keep = np.isfinite(weights) & (weights >= min_w)
    rows = rows[keep]
    cols = cols[keep]
    weights = weights[keep]
    edges = [(int(i), int(j)) for i, j in zip(rows.tolist(), cols.tolist())]
    return edges, weights.astype(float).tolist()


def cluster_with_leiden(
    sim01: np.ndarray,
    resolution: float,
    connectivity: csr_matrix | None = None,
    objective_function: str = "modularity",
    n_iterations: int = 2,
    beta: float = 0.01,
    min_edge_weight: float = 0.0,
) -> np.ndarray:
    try:
        import igraph as ig
    except ImportError as exc:
        raise ImportError(
            "Leiden clustering requires python-igraph. Install `igraph>=0.11` to use clustering.method='leiden'."
        ) from exc

    n = int(sim01.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if n == 1:
        return np.array([0], dtype=np.int32)

    edges, weights = _edges_from_connectivity(sim01, connectivity, min_edge_weight=min_edge_weight)
    if not edges:
        return np.arange(n, dtype=np.int32)

    graph = ig.Graph(n=n, edges=edges, directed=False)
    partition = graph.community_leiden(
        objective_function=str(objective_function),
        weights=weights,
        resolution=float(resolution),
        beta=float(beta),
        n_iterations=max(1, int(n_iterations)),
    )
    return np.asarray(partition.membership, dtype=np.int32)


def tune_leiden_resolution(
    sim01: np.ndarray,
    labels_int: np.ndarray,
    resolution_grid: list[float],
    connectivity: csr_matrix | None,
    objective_function: str,
    n_iterations: int,
    beta: float,
    min_edge_weight: float,
    ari_tie_margin: float = 0.002,
) -> tuple[float, dict[str, object]]:
    if not resolution_grid:
        raise ValueError("clustering.leiden_resolution_grid must not be empty.")

    best_ari = -1e9
    best_recall = -1e9
    best_n_clusters = 10**9
    best_resolution = float(resolution_grid[0])
    for resolution in resolution_grid:
        pred = cluster_with_leiden(
            sim01=sim01,
            resolution=float(resolution),
            connectivity=connectivity,
            objective_function=objective_function,
            n_iterations=n_iterations,
            beta=beta,
            min_edge_weight=min_edge_weight,
        )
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
            best_n_clusters = n_clusters
            best_resolution = float(resolution)

    return best_ari, {
        "resolution": float(best_resolution),
        "objective_function": str(objective_function),
        "n_iterations": int(n_iterations),
        "beta": float(beta),
        "min_edge_weight": float(min_edge_weight),
    }
