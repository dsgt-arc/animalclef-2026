from __future__ import annotations

import numpy as np


def top_b_from_knn(indices: np.ndarray, scores: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, int]:
    if b < 1:
        raise ValueError(f"retrieval.b must be >= 1, got {b}")
    if indices.shape != scores.shape:
        raise ValueError(
            f"indices and scores must have matching shape, got {indices.shape} vs {scores.shape}"
        )

    b_eff = min(int(b), int(indices.shape[1]))
    return indices[:, :b_eff], scores[:, :b_eff], b_eff
