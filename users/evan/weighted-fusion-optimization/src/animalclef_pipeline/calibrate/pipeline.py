from __future__ import annotations

from itertools import combinations
from typing import Protocol

import numpy as np

from .isotonic import IsotonicCalibrator, fit_isotonic_from_pairs, fit_isotonic_pchip_from_pairs
from .platt import PlattCalibrator, fit_platt_from_pairs


class ScoreCalibrator(Protocol):
    def predict(self, scores: np.ndarray) -> np.ndarray: ...


SUPPORTED_CALIBRATION_METHODS = {
    "isotonic",
    "isotonic_pchip",
    "platt",
    "sigmoid",
    "logistic",
    "none",
    "off",
    "disabled",
}


def normalize_calibration_method(method: str) -> str:
    m = str(method).strip().lower()
    if m in {"isotonic"}:
        return "isotonic"
    if m in {"isotonic_pchip", "pchip", "isotonic-pchip"}:
        return "isotonic_pchip"
    if m in {"platt", "sigmoid", "logistic"}:
        return "platt"
    if m in {"none", "off", "disabled"}:
        return "none"
    raise ValueError(
        f"Unsupported calibration.method='{method}'. "
        f"Supported methods: {sorted(SUPPORTED_CALIBRATION_METHODS)}"
    )


def fit_calibrator_from_pairs(
    method: str,
    scores_matrix: np.ndarray,
    labels: np.ndarray,
    pairs: list[tuple[int, int]],
    min_pairs: int,
) -> ScoreCalibrator | None:
    resolved = normalize_calibration_method(method)
    if resolved == "none":
        return None
    if resolved == "isotonic":
        return fit_isotonic_from_pairs(
            scores_matrix=scores_matrix,
            labels=labels,
            pairs=pairs,
            min_pairs=min_pairs,
        )
    if resolved == "isotonic_pchip":
        return fit_isotonic_pchip_from_pairs(
            scores_matrix=scores_matrix,
            labels=labels,
            pairs=pairs,
            min_pairs=min_pairs,
        )
    if resolved == "platt":
        return fit_platt_from_pairs(
            scores_matrix=scores_matrix,
            labels=labels,
            pairs=pairs,
            min_pairs=min_pairs,
        )
    raise RuntimeError(f"Unhandled calibration method: {resolved}")


def sample_calibration_pairs(
    labels: np.ndarray,
    candidate_pairs: list[tuple[int, int]],
    positives_per_id: int,
    hard_negative_ratio: float,
    seed: int,
) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    labels = labels.astype(str)

    pos_pairs: list[tuple[int, int]] = []
    by_id: dict[str, list[int]] = {}
    for idx, y in enumerate(labels):
        by_id.setdefault(y, []).append(idx)

    for _, idxs in by_id.items():
        if len(idxs) < 2:
            continue
        combos = list(combinations(idxs, 2))
        if len(combos) > positives_per_id:
            chosen = rng.choice(len(combos), size=positives_per_id, replace=False)
            combos = [combos[i] for i in chosen]
        pos_pairs.extend((int(a), int(b)) if a < b else (int(b), int(a)) for a, b in combos)

    pos_set = set(pos_pairs)

    hard_neg = []
    for i, j in candidate_pairs:
        if labels[i] != labels[j]:
            hard_neg.append((i, j) if i < j else (j, i))
    hard_neg = list(dict.fromkeys(hard_neg))

    total_neg = max(1, len(pos_pairs))
    n_hard = int(total_neg * hard_negative_ratio)
    n_rand = max(0, total_neg - n_hard)

    hard_chosen: list[tuple[int, int]] = []
    if hard_neg:
        n_h = min(n_hard, len(hard_neg))
        idx_h = rng.choice(len(hard_neg), size=n_h, replace=False)
        hard_chosen = [hard_neg[i] for i in idx_h]

    rand_neg: list[tuple[int, int]] = []
    n = len(labels)
    attempts = 0
    while len(rand_neg) < n_rand and attempts < max(5000, 20 * n_rand):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        attempts += 1
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        if labels[a] == labels[b]:
            continue
        if (a, b) in pos_set:
            continue
        rand_neg.append((a, b))
    rand_neg = list(dict.fromkeys(rand_neg))

    all_pairs = list(dict.fromkeys(pos_pairs + hard_chosen + rand_neg))
    return all_pairs


def apply_calibrator(matrix: np.ndarray, calibrator: ScoreCalibrator | None) -> np.ndarray:
    if calibrator is None:
        out = matrix.astype(np.float32).copy()
        finite = np.isfinite(out)
        if not finite.any():
            return out
        lo = float(np.nanmin(out[finite]))
        hi = float(np.nanmax(out[finite]))
        # Keep [0, 1] scores unchanged; normalize raw count-like channels.
        if lo < 0.0 or hi > 1.0:
            if hi <= lo + 1e-12:
                out[finite] = 0.0
            else:
                out[finite] = (out[finite] - lo) / (hi - lo)
                out[finite] = np.clip(out[finite], 0.0, 1.0)
        return out

    out = matrix.copy().astype(np.float32)
    finite = np.isfinite(out)
    out[finite] = calibrator.predict(out[finite])
    return out


__all__ = [
    "IsotonicCalibrator",
    "PlattCalibrator",
    "ScoreCalibrator",
    "SUPPORTED_CALIBRATION_METHODS",
    "normalize_calibration_method",
    "sample_calibration_pairs",
    "fit_isotonic_from_pairs",
    "fit_isotonic_pchip_from_pairs",
    "fit_platt_from_pairs",
    "fit_calibrator_from_pairs",
    "apply_calibrator",
]
