from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

from ..eval import pairwise_f1
from .selection import is_better_candidate


def _distance_from_similarity(sim01: np.ndarray) -> np.ndarray:
    dist = np.clip(1.0 - sim01, 0.0, 1.0).astype(np.float32)
    dist[~np.isfinite(dist)] = 1.0
    np.fill_diagonal(dist, 0.0)
    return dist


def relabel_noise_as_singletons(labels: np.ndarray) -> np.ndarray:
    out = np.asarray(labels, dtype=np.int64).copy()
    noise_idx = np.where(out < 0)[0]
    if noise_idx.size == 0:
        return out.astype(np.int32)
    non_noise = out[out >= 0]
    next_label = int(non_noise.max() + 1) if non_noise.size else 0
    for idx in noise_idx.tolist():
        out[idx] = next_label
        next_label += 1
    return out.astype(np.int32)


def cluster_with_hdbscan(
    sim01: np.ndarray,
    min_cluster_size: int,
    min_samples: int | None = None,
    cluster_selection_method: str = "eom",
    allow_single_cluster: bool = False,
) -> np.ndarray:
    dist = _distance_from_similarity(sim01)
    model = HDBSCAN(
        metric="precomputed",
        min_cluster_size=max(2, int(min_cluster_size)),
        min_samples=None if min_samples is None else max(1, int(min_samples)),
        cluster_selection_method=str(cluster_selection_method),
        allow_single_cluster=bool(allow_single_cluster),
    )
    labels = model.fit_predict(dist)
    return relabel_noise_as_singletons(labels)


def tune_hdbscan_params(
    sim01: np.ndarray,
    labels_int: np.ndarray,
    min_cluster_size_grid: list[int],
    min_samples_grid: list[int | None],
    cluster_selection_methods: list[str],
    allow_single_cluster: bool,
    ari_tie_margin: float = 0.002,
) -> tuple[float, dict[str, object]]:
    if not min_cluster_size_grid:
        raise ValueError("clustering.hdbscan_min_cluster_size_grid must not be empty.")
    if not min_samples_grid:
        min_samples_grid = [None]
    if not cluster_selection_methods:
        cluster_selection_methods = ["eom"]

    best_ari = -1e9
    best_recall = -1e9
    best_n_clusters = 10**9
    best_params: dict[str, object] = {
        "min_cluster_size": int(min_cluster_size_grid[0]),
        "min_samples": min_samples_grid[0],
        "cluster_selection_method": str(cluster_selection_methods[0]),
        "allow_single_cluster": bool(allow_single_cluster),
    }

    for min_cluster_size in min_cluster_size_grid:
        for min_samples in min_samples_grid:
            for selection_method in cluster_selection_methods:
                pred = cluster_with_hdbscan(
                    sim01,
                    min_cluster_size=int(min_cluster_size),
                    min_samples=min_samples,
                    cluster_selection_method=str(selection_method),
                    allow_single_cluster=allow_single_cluster,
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
                    best_params = {
                        "min_cluster_size": int(min_cluster_size),
                        "min_samples": None if min_samples is None else int(min_samples),
                        "cluster_selection_method": str(selection_method),
                        "allow_single_cluster": bool(allow_single_cluster),
                    }

    return best_ari, best_params
