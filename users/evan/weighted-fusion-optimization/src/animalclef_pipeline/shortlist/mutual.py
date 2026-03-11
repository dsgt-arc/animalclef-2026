from __future__ import annotations

import numpy as np


def build_pairs_from_knn(indices: np.ndarray, mutual: bool = True) -> list[tuple[int, int]]:
    if indices.ndim != 2:
        raise ValueError(f"indices must be a rank-2 matrix, got shape={indices.shape}")

    n, _ = indices.shape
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
