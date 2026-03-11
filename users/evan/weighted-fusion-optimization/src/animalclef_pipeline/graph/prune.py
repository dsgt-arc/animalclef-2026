from __future__ import annotations

import numpy as np


def select_edges_by_threshold(
    pairs: list[tuple[int, int]],
    scores: np.ndarray,
    threshold: float,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    keep_pairs: list[tuple[int, int]] = []
    keep_scores: list[float] = []
    for (i, j), s in zip(pairs, scores):
        ss = float(s)
        if np.isfinite(ss) and ss >= threshold:
            keep_pairs.append((int(i), int(j)))
            keep_scores.append(ss)
    return keep_pairs, np.asarray(keep_scores, dtype=np.float32)


def select_mutual_edges(directed_edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    directed: set[tuple[int, int]] = set()
    for i, j in directed_edges:
        a = int(i)
        b = int(j)
        if a == b:
            continue
        directed.add((a, b))

    out: set[tuple[int, int]] = set()
    for i, j in directed:
        if (j, i) in directed:
            a, b = (i, j) if i < j else (j, i)
            out.add((a, b))
    return sorted(out)


__all__ = [
    "select_edges_by_threshold",
    "select_mutual_edges",
]
