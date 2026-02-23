from __future__ import annotations

import numpy as np


def build_knn_from_similarity(sim01: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = sim01.shape[0]
    k = min(max(1, k), max(1, n - 1))

    work = sim01.copy().astype(np.float32)
    np.fill_diagonal(work, -np.inf)

    idx = np.argpartition(work, -k, axis=1)[:, -k:]
    row = np.arange(n)[:, None]
    scores = work[row, idx]

    # Deterministic tie-break: higher score first, then lower neighbor index.
    order = np.empty_like(idx, dtype=np.int32)
    for r in range(n):
        order[r] = np.lexsort((idx[r], -scores[r]))
    idx = np.take_along_axis(idx, order, axis=1)
    scores = np.take_along_axis(scores, order, axis=1)
    return idx.astype(np.int32), scores.astype(np.float32)


def top_b_from_knn(indices: np.ndarray, scores: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, int]:
    if b < 1:
        raise ValueError(f"retrieval.b must be >= 1, got {b}")
    if indices.shape != scores.shape:
        raise ValueError(
            f"indices and scores must have matching shape, got {indices.shape} vs {scores.shape}"
        )

    b_eff = min(int(b), int(indices.shape[1]))
    return indices[:, :b_eff], scores[:, :b_eff], b_eff


def build_pairs_from_knn(indices: np.ndarray, mutual: bool = True) -> list[tuple[int, int]]:
    n, k = indices.shape
    pair_set: set[tuple[int, int]] = set()

    if mutual:
        neighbor_sets = [set(indices[i].tolist()) for i in range(n)]
        for i in range(n):
            for j in indices[i]:
                j_int = int(j)
                if i == j_int:
                    continue
                if i not in neighbor_sets[j_int]:
                    continue
                a, b = (i, j_int) if i < j_int else (j_int, i)
                pair_set.add((a, b))
    else:
        for i in range(n):
            for j in indices[i]:
                j_int = int(j)
                if i == j_int:
                    continue
                a, b = (i, j_int) if i < j_int else (j_int, i)
                pair_set.add((a, b))

    return sorted(pair_set)
