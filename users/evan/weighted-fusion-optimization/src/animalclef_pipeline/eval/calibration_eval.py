from __future__ import annotations

import numpy as np


def _prepare_binary_inputs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    yt_raw = np.asarray(y_true).reshape(-1)
    yp_raw = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if yt_raw.shape[0] != yp_raw.shape[0]:
        raise ValueError(f"y_true and y_prob length mismatch: {yt_raw.shape[0]} vs {yp_raw.shape[0]}")
    if yt_raw.size == 0:
        return np.empty((0,), dtype=np.int8), np.empty((0,), dtype=np.float64)

    finite_mask = np.isfinite(yp_raw)
    if np.issubdtype(yt_raw.dtype, np.number):
        yt_num = np.asarray(yt_raw, dtype=np.float64)
        finite_mask &= np.isfinite(yt_num)
        yt_f = yt_num[finite_mask]
        if yt_f.size == 0:
            return np.empty((0,), dtype=np.int8), np.empty((0,), dtype=np.float64)
        if not np.all(np.isclose(yt_f, 0.0) | np.isclose(yt_f, 1.0)):
            raise ValueError("y_true must be binary with values in {0,1}")
        yt_bin = np.rint(yt_f).astype(np.int8)
    else:
        yt_obj = yt_raw[finite_mask]
        if yt_obj.size == 0:
            return np.empty((0,), dtype=np.int8), np.empty((0,), dtype=np.float64)
        uniq = np.unique(yt_obj)
        if uniq.size > 2:
            raise ValueError(f"y_true must be binary; found {uniq.size} unique classes")
        if uniq.size == 1:
            yt_bin = np.zeros((yt_obj.size,), dtype=np.int8)
        else:
            yt_bin = (yt_obj == uniq[1]).astype(np.int8)

    yp = np.clip(yp_raw[finite_mask], 0.0, 1.0)
    return yt_bin, yp


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    yt, yp = _prepare_binary_inputs(y_true, y_prob)
    if yt.size == 0:
        return 0.0
    bins = max(1, int(n_bins))
    edges = np.linspace(0.0, 1.0, bins + 1, dtype=np.float64)
    ids = np.searchsorted(edges, yp, side="right") - 1
    ids = np.clip(ids, 0, bins - 1)

    ece = 0.0
    n = float(yt.size)
    for b in range(bins):
        m = ids == b
        if not np.any(m):
            continue
        acc = float(np.mean(yt[m]))
        conf = float(np.mean(yp[m]))
        ece += (float(np.sum(m)) / n) * abs(acc - conf)
    return float(ece)


def brier_score(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    yt, yp = _prepare_binary_inputs(y_true, y_prob)
    if yt.size == 0:
        return 0.0
    return float(np.mean((yp - yt.astype(np.float64)) ** 2))


def calibration_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> dict[str, object]:
    yt, yp = _prepare_binary_inputs(y_true, y_prob)
    bins = max(1, int(n_bins))
    edges = np.linspace(0.0, 1.0, bins + 1, dtype=np.float64)

    if yt.size == 0:
        return {
            "n_samples": 0,
            "n_bins": bins,
            "bin_lower": edges[:-1].tolist(),
            "bin_upper": edges[1:].tolist(),
            "bin_center": ((edges[:-1] + edges[1:]) * 0.5).tolist(),
            "bin_count": [0] * bins,
            "bin_accuracy": [None] * bins,
            "bin_confidence": [None] * bins,
            "ece": 0.0,
            "brier": 0.0,
        }

    ids = np.searchsorted(edges, yp, side="right") - 1
    ids = np.clip(ids, 0, bins - 1)

    count = np.zeros((bins,), dtype=np.int64)
    acc = np.full((bins,), np.nan, dtype=np.float64)
    conf = np.full((bins,), np.nan, dtype=np.float64)
    for b in range(bins):
        m = ids == b
        c = int(np.sum(m))
        count[b] = c
        if c == 0:
            continue
        acc[b] = float(np.mean(yt[m]))
        conf[b] = float(np.mean(yp[m]))

    return {
        "n_samples": int(yt.size),
        "n_bins": bins,
        "bin_lower": edges[:-1].tolist(),
        "bin_upper": edges[1:].tolist(),
        "bin_center": ((edges[:-1] + edges[1:]) * 0.5).tolist(),
        "bin_count": count.astype(int).tolist(),
        "bin_accuracy": [None if np.isnan(v) else float(v) for v in acc.tolist()],
        "bin_confidence": [None if np.isnan(v) else float(v) for v in conf.tolist()],
        "ece": expected_calibration_error(yt, yp, n_bins=bins),
        "brier": brier_score(yt, yp),
    }


__all__ = [
    "expected_calibration_error",
    "brier_score",
    "calibration_curve_data",
]
