from __future__ import annotations

import numpy as np


def build_knn_from_similarity(sim01: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if sim01.ndim != 2 or sim01.shape[0] != sim01.shape[1]:
        raise ValueError(f"sim01 must be a square matrix, got shape={sim01.shape}")

    n = int(sim01.shape[0])
    k = min(max(1, int(k)), max(1, n - 1))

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
