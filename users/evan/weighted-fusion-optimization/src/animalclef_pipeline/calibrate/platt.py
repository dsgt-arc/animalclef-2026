from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class PlattCalibrator:
    model: LogisticRegression

    def predict(self, scores: np.ndarray) -> np.ndarray:
        x = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        y = self.model.predict_proba(x)[:, 1]
        return y.astype(np.float32)


def fit_platt_from_pairs(
    scores_matrix: np.ndarray,
    labels: np.ndarray,
    pairs: list[tuple[int, int]],
    min_pairs: int,
    *,
    c: float = 1.0,
    max_iter: int = 1000,
) -> PlattCalibrator | None:
    if not pairs:
        return None
    if scores_matrix.ndim != 2 or scores_matrix.shape[0] != scores_matrix.shape[1]:
        raise ValueError(f"scores_matrix must be square, got shape={scores_matrix.shape}")

    labels = labels.astype(str)
    x_vals: list[float] = []
    y_vals: list[int] = []
    for i, j in pairs:
        s = scores_matrix[i, j]
        if not np.isfinite(s):
            continue
        x_vals.append(float(s))
        y_vals.append(1 if labels[i] == labels[j] else 0)

    if len(x_vals) < min_pairs:
        return None
    if len(set(y_vals)) < 2:
        return None

    model = LogisticRegression(
        C=float(c),
        solver="lbfgs",
        max_iter=int(max_iter),
        random_state=0,
    )
    model.fit(np.asarray(x_vals, dtype=np.float64).reshape(-1, 1), np.asarray(y_vals, dtype=np.int32))
    return PlattCalibrator(model=model)
