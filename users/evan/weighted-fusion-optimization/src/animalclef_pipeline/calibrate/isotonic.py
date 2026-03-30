from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression


@dataclass
class IsotonicCalibrator:
    model: IsotonicRegression
    spline: PchipInterpolator | None = None
    x_lo: float | None = None
    x_hi: float | None = None
    y_lo: float | None = None
    y_hi: float | None = None

    def predict(self, scores: np.ndarray) -> np.ndarray:
        x = np.asarray(scores, dtype=np.float64)
        if self.spline is None:
            y = self.model.predict(x)
        else:
            y = self.spline(x)
            if self.x_lo is not None and self.y_lo is not None:
                y = np.where(x < self.x_lo, self.y_lo, y)
            if self.x_hi is not None and self.y_hi is not None:
                y = np.where(x > self.x_hi, self.y_hi, y)
        # Tiny epsilon tie-break preserves deterministic ordering on exact ties.
        y = y + x * np.finfo(np.float64).eps
        return y.astype(np.float32)


def _fit_isotonic_from_pairs(
    scores_matrix: np.ndarray,
    labels: np.ndarray,
    pairs: list[tuple[int, int]],
    min_pairs: int,
    *,
    use_pchip: bool,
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

    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(x, y)

    calibrator = IsotonicCalibrator(model=model)
    if not use_pchip:
        return calibrator

    x_thresholds = np.asarray(getattr(model, "X_thresholds_", []), dtype=np.float64)
    if x_thresholds.size < 2:
        return calibrator

    # Mirror the WildFusion idea: interpolate isotonic support points so the
    # ranking path is smooth and monotone instead of stepwise-constant.
    x_midpoints = (x_thresholds[:-1] + x_thresholds[1:]) / 2.0
    x_support = np.concatenate([x_midpoints, [x_thresholds[0], x_thresholds[-1]]])
    x_support = np.unique(np.sort(x_support))
    if x_support.size < 2:
        return calibrator

    y_support = np.asarray(model.predict(x_support), dtype=np.float64)
    calibrator.spline = PchipInterpolator(x_support, y_support, extrapolate=True)
    calibrator.x_lo = float(x_thresholds[0])
    calibrator.x_hi = float(x_thresholds[-1])
    calibrator.y_lo = float(y_support[0])
    calibrator.y_hi = float(y_support[-1])
    return calibrator


def fit_isotonic_from_pairs(
    scores_matrix: np.ndarray,
    labels: np.ndarray,
    pairs: list[tuple[int, int]],
    min_pairs: int,
) -> IsotonicCalibrator | None:
    return _fit_isotonic_from_pairs(
        scores_matrix=scores_matrix,
        labels=labels,
        pairs=pairs,
        min_pairs=min_pairs,
        use_pchip=False,
    )


def fit_isotonic_pchip_from_pairs(
    scores_matrix: np.ndarray,
    labels: np.ndarray,
    pairs: list[tuple[int, int]],
    min_pairs: int,
) -> IsotonicCalibrator | None:
    return _fit_isotonic_from_pairs(
        scores_matrix=scores_matrix,
        labels=labels,
        pairs=pairs,
        min_pairs=min_pairs,
        use_pchip=True,
    )
