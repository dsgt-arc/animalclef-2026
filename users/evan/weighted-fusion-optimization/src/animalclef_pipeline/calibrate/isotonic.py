from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class IsotonicCalibrator:
    model: IsotonicRegression

    def predict(self, scores: np.ndarray) -> np.ndarray:
        x = np.asarray(scores, dtype=np.float64)
        y = self.model.predict(x)
        # Tiny epsilon tie-break preserves deterministic ordering on exact ties.
        y = y + x * np.finfo(np.float64).eps
        return y.astype(np.float32)


def fit_isotonic_from_pairs(
    scores_matrix: np.ndarray,
    labels: np.ndarray,
    pairs: list[tuple[int, int]],
    min_pairs: int,
) -> IsotonicCalibrator | None:
    if not pairs:
        return None
    if scores_matrix.ndim != 2 or scores_matrix.shape[0] != scores_matrix.shape[1]:
        raise ValueError(f"scores_matrix must be square, got shape={scores_matrix.shape}")

    labels = labels.astype(str)
    x_vals: list[float] = []
    y_vals: list[float] = []
    for i, j in pairs:
        s = scores_matrix[i, j]
        if not np.isfinite(s):
            continue
        x_vals.append(float(s))
        y_vals.append(1.0 if labels[i] == labels[j] else 0.0)

    if len(x_vals) < min_pairs:
        return None
    if len(set(y_vals)) < 2:
        return None

    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(np.asarray(x_vals, dtype=np.float64), np.asarray(y_vals, dtype=np.float64))
    return IsotonicCalibrator(model=model)
