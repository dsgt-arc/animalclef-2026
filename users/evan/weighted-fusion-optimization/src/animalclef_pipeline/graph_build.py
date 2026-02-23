from __future__ import annotations

import numpy as np


def select_edges_by_threshold(
    pairs: list[tuple[int, int]],
    scores: np.ndarray,
    threshold: float,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    keep_pairs: list[tuple[int, int]] = []
    keep_scores = []
    for (i, j), s in zip(pairs, scores, strict=True):
        ss = float(s)
        if np.isfinite(ss) and ss >= threshold:
            keep_pairs.append((i, j))
            keep_scores.append(ss)
    return keep_pairs, np.asarray(keep_scores, dtype=np.float32)


def graph_stats(n_nodes: int, pairs: list[tuple[int, int]]) -> dict[str, float]:
    deg = np.zeros(n_nodes, dtype=np.int32)
    for i, j in pairs:
        deg[i] += 1
        deg[j] += 1
    nonzero = deg[deg > 0]
    return {
        "n_nodes": int(n_nodes),
        "n_edges": int(len(pairs)),
        "mean_degree": float(nonzero.mean()) if nonzero.size else 0.0,
        "max_degree": float(deg.max()) if deg.size else 0.0,
    }
