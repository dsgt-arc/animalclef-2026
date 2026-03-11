from __future__ import annotations

from typing import Any

import numpy as np

from .base import MatchStats


def _safe_ratio(num: float, den: float) -> float:
    if den <= 0.0:
        return 0.0
    return float(num) / float(den)


def compute_match_ratio(num_matches: int, n_features_a: int, n_features_b: int) -> float:
    return _safe_ratio(float(max(0, int(num_matches))), float(max(1, min(int(n_features_a), int(n_features_b)))))


def compute_inlier_ratio(num_inliers: int, num_matches: int) -> float:
    return _safe_ratio(float(max(0, int(num_inliers))), float(max(1, int(num_matches))))


def summarize_match_stats(
    num_matches: int,
    n_features_a: int,
    n_features_b: int,
    num_inliers: int | None = None,
) -> MatchStats:
    match_ratio = compute_match_ratio(num_matches, n_features_a, n_features_b)
    inlier_ratio = None
    if num_inliers is not None:
        inlier_ratio = compute_inlier_ratio(num_inliers, num_matches)
    return MatchStats(
        num_matches=max(0, int(num_matches)),
        num_inliers=None if num_inliers is None else max(0, int(num_inliers)),
        match_ratio=float(match_ratio),
        inlier_ratio=None if inlier_ratio is None else float(inlier_ratio),
    )


def match_score_from_stats(stats: MatchStats, mode: str = "matches") -> float:
    key = str(mode).strip().lower()
    if key in {"matches", "num_matches", "count"}:
        return float(stats.num_matches)
    if key in {"match_ratio", "ratio"}:
        return float(stats.match_ratio or 0.0)
    if key in {"inliers", "num_inliers"}:
        return float(stats.num_inliers or 0)
    if key in {"inlier_ratio"}:
        return float(stats.inlier_ratio or 0.0)
    raise ValueError(
        f"Unsupported match score mode='{mode}'. "
        "Use one of: matches, match_ratio, inliers, inlier_ratio."
    )


def match_count_from_indices(idxs: Any) -> int:
    if idxs is None:
        return 0
    if hasattr(idxs, "shape") and len(getattr(idxs, "shape")) > 0:
        try:
            return int(idxs.shape[0])
        except Exception:
            pass
    if hasattr(idxs, "__len__"):
        try:
            return int(len(idxs))
        except Exception:
            pass
    return 0


def normalize_similarity_output(raw: Any) -> np.ndarray | dict[str, np.ndarray]:
    """Normalize wildlife-tools similarity output to float32 array(s).

    Returns a single ``np.ndarray`` when the raw output is a single matrix
    (e.g. ``CosineSimilarity`` or single-threshold ``CollectCounts``).

    Returns ``dict[str, np.ndarray]`` when the raw output contains multiple
    threshold channels (multi-threshold ``CollectCounts``), keyed by
    ``"t{threshold}"`` so each channel can be calibrated independently.
    """
    if isinstance(raw, np.ndarray):
        return raw.astype(np.float32)

    if isinstance(raw, dict):
        if "score" in raw and isinstance(raw["score"], np.ndarray):
            return raw["score"].astype(np.float32)

        numeric_keys = [k for k in raw if isinstance(k, (float, int))]
        if len(numeric_keys) == 1:
            return np.asarray(raw[numeric_keys[0]], dtype=np.float32)
        if len(numeric_keys) > 1:
            return {
                f"t{k}": np.asarray(raw[k], dtype=np.float32)
                for k in sorted(numeric_keys)
            }

    return np.asarray(raw, dtype=np.float32)
