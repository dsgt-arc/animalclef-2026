from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Mapping

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..calibrate.pipeline import sample_calibration_pairs


def _validate_labels_1d(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {arr.shape}")
    return arr


def _pairs_array(
    pairs: list[tuple[int, int]] | np.ndarray,
    *,
    n_items: int | None = None,
    deduplicate: bool = False,
) -> np.ndarray:
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"pairs must be shape (N, 2), got shape {arr.shape}")

    out = arr.copy()
    lo = np.minimum(out[:, 0], out[:, 1])
    hi = np.maximum(out[:, 0], out[:, 1])
    out[:, 0] = lo
    out[:, 1] = hi
    out = out[out[:, 0] != out[:, 1]]

    if n_items is not None:
        n = int(n_items)
        valid = (out[:, 0] >= 0) & (out[:, 1] >= 0) & (out[:, 0] < n) & (out[:, 1] < n)
        out = out[valid]

    if deduplicate and out.size > 0:
        _, idx = np.unique(out, axis=0, return_index=True)
        out = out[np.sort(idx)]

    return out.astype(np.int32, copy=False)


def pair_labels_from_pairs(
    pairs: list[tuple[int, int]] | np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    y = _validate_labels_1d(labels)
    p = _pairs_array(pairs, n_items=len(y), deduplicate=False)
    if p.shape[0] == 0:
        return np.empty((0,), dtype=np.int8)
    pair_y = (y[p[:, 0]] == y[p[:, 1]]).astype(np.int8)
    return pair_y


def build_pair_benchmark_set(
    labels: np.ndarray,
    *,
    candidate_pairs: list[tuple[int, int]] | np.ndarray | None = None,
    positives_per_id: int = 16,
    hard_negative_ratio: float = 0.7,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    y = _validate_labels_1d(labels).astype(str)
    n = int(y.shape[0])
    cand = _pairs_array(candidate_pairs if candidate_pairs is not None else [], n_items=n, deduplicate=True)

    sampled = sample_calibration_pairs(
        labels=y,
        candidate_pairs=[(int(i), int(j)) for i, j in cand.tolist()],
        positives_per_id=int(positives_per_id),
        hard_negative_ratio=float(hard_negative_ratio),
        seed=int(seed),
    )

    pairs = _pairs_array(sampled, n_items=n, deduplicate=True)
    pair_y = pair_labels_from_pairs(pairs, y)
    pos = int(np.sum(pair_y == 1))
    neg = int(np.sum(pair_y == 0))
    meta: dict[str, float | int] = {
        "n_items": n,
        "n_candidate_pairs": int(cand.shape[0]),
        "n_pairs": int(pairs.shape[0]),
        "n_pos_pairs": pos,
        "n_neg_pairs": neg,
        "pos_rate": float(pos / max(1, pairs.shape[0])),
        "positives_per_id": int(positives_per_id),
        "hard_negative_ratio": float(hard_negative_ratio),
        "seed": int(seed),
    }
    return pairs, pair_y, meta


def save_pair_benchmark(
    path: str | Path,
    pairs: list[tuple[int, int]] | np.ndarray,
    pair_labels: np.ndarray,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    p = _pairs_array(pairs, n_items=None, deduplicate=False)
    y = np.asarray(pair_labels).reshape(-1)
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"pairs and pair_labels length mismatch: {p.shape[0]} vs {y.shape[0]}")
    if y.ndim != 1:
        raise ValueError(f"pair_labels must be 1D, got shape {y.shape}")

    payload = {
        "pair_i": p[:, 0].astype(np.int32, copy=False),
        "pair_j": p[:, 1].astype(np.int32, copy=False),
        "pair_label": y.astype(np.int8, copy=False),
        "metadata_json": np.asarray(json.dumps(dict(metadata or {})), dtype=np.str_),
    }
    np.savez_compressed(out_path, **payload)
    return out_path


def load_pair_benchmark(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        if "pair_i" not in data or "pair_j" not in data or "pair_label" not in data:
            raise ValueError(f"Invalid benchmark file {in_path}: missing one of pair_i/pair_j/pair_label")
        i = np.asarray(data["pair_i"], dtype=np.int32).reshape(-1)
        j = np.asarray(data["pair_j"], dtype=np.int32).reshape(-1)
        y = np.asarray(data["pair_label"], dtype=np.int8).reshape(-1)
        if i.shape[0] != j.shape[0] or i.shape[0] != y.shape[0]:
            raise ValueError(
                f"Invalid benchmark file {in_path}: length mismatch "
                f"{i.shape[0]} vs {j.shape[0]} vs {y.shape[0]}"
            )
        pairs = np.stack([i, j], axis=1).astype(np.int32, copy=False)
        meta_raw = data["metadata_json"] if "metadata_json" in data else np.asarray("{}")
        meta_text = str(np.asarray(meta_raw).item())
    meta = json.loads(meta_text) if meta_text else {}
    return pairs, y, meta


def pair_scores_from_matrix(
    score_matrix: np.ndarray,
    pairs: list[tuple[int, int]] | np.ndarray,
) -> np.ndarray:
    s = np.asarray(score_matrix)
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        raise ValueError(f"score_matrix must be square (N, N), got shape {s.shape}")
    p = _pairs_array(pairs, n_items=int(s.shape[0]), deduplicate=False)
    if p.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    return np.asarray(s[p[:, 0], p[:, 1]], dtype=np.float32)


def score_distribution_summary(
    scores: np.ndarray,
    pair_labels: np.ndarray,
) -> dict[str, float | int | None]:
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    y = np.asarray(pair_labels).reshape(-1)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores and pair_labels length mismatch: {s.shape[0]} vs {y.shape[0]}")

    finite = np.isfinite(s)
    s_fin = s[finite]
    y_fin = y[finite]
    if s_fin.size == 0:
        return {
            "n_pairs": int(s.size),
            "n_finite_scores": 0,
            "finite_score_rate": 0.0,
            "score_min": None,
            "score_max": None,
            "score_mean": None,
            "score_std": None,
            "score_q05": None,
            "score_q50": None,
            "score_q95": None,
            "score_mean_pos": None,
            "score_mean_neg": None,
        }

    pos = y_fin == 1
    neg = y_fin == 0
    return {
        "n_pairs": int(s.size),
        "n_finite_scores": int(s_fin.size),
        "finite_score_rate": float(s_fin.size / max(1, s.size)),
        "score_min": float(np.min(s_fin)),
        "score_max": float(np.max(s_fin)),
        "score_mean": float(np.mean(s_fin)),
        "score_std": float(np.std(s_fin)),
        "score_q05": float(np.quantile(s_fin, 0.05)),
        "score_q50": float(np.quantile(s_fin, 0.50)),
        "score_q95": float(np.quantile(s_fin, 0.95)),
        "score_mean_pos": float(np.mean(s_fin[pos])) if np.any(pos) else None,
        "score_mean_neg": float(np.mean(s_fin[neg])) if np.any(neg) else None,
    }


def evaluate_pair_scores(
    scores: np.ndarray,
    pair_labels: np.ndarray,
    *,
    matcher_runtime_seconds: float | None = None,
    score_lookup_seconds: float | None = None,
) -> dict[str, float | int | None]:
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    y = np.asarray(pair_labels).reshape(-1)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores and pair_labels length mismatch: {s.shape[0]} vs {y.shape[0]}")

    finite = np.isfinite(s)
    s_fin = s[finite]
    y_fin = y[finite]
    has_two_classes = np.unique(y_fin).size >= 2

    roc_auc: float | None = None
    pr_auc: float | None = None
    if s_fin.size > 0 and has_two_classes:
        roc_auc = float(roc_auc_score(y_fin, s_fin))
        pr_auc = float(average_precision_score(y_fin, s_fin))

    out: dict[str, float | int | None] = {
        "n_pairs": int(s.size),
        "n_finite_scores": int(s_fin.size),
        "n_pos_pairs": int(np.sum(y == 1)),
        "n_neg_pairs": int(np.sum(y == 0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "matcher_runtime_seconds": (
            float(matcher_runtime_seconds) if matcher_runtime_seconds is not None else None
        ),
        "matcher_runtime_seconds_per_pair": (
            float(matcher_runtime_seconds) / max(1, int(s.size))
            if matcher_runtime_seconds is not None
            else None
        ),
        "score_lookup_seconds": float(score_lookup_seconds) if score_lookup_seconds is not None else None,
        "score_lookup_seconds_per_pair": (
            float(score_lookup_seconds) / max(1, int(s.size))
            if score_lookup_seconds is not None
            else None
        ),
    }
    out.update(score_distribution_summary(s, y))
    return out


def evaluate_pair_benchmark(
    *,
    pairs: list[tuple[int, int]] | np.ndarray,
    pair_labels: np.ndarray,
    matcher_scores: Mapping[str, np.ndarray],
    matcher_runtime_seconds: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float | int | None]]:
    p = _pairs_array(pairs, n_items=None, deduplicate=False)
    y = np.asarray(pair_labels).reshape(-1)
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"pairs and pair_labels length mismatch: {p.shape[0]} vs {y.shape[0]}")

    results: dict[str, dict[str, float | int | None]] = {}
    for name, raw in matcher_scores.items():
        t0 = time.perf_counter()
        arr = np.asarray(raw)
        if arr.ndim == 2:
            scores = pair_scores_from_matrix(arr, p)
        elif arr.ndim == 1:
            if arr.shape[0] != p.shape[0]:
                raise ValueError(
                    f"matcher '{name}' score vector length mismatch: {arr.shape[0]} vs {p.shape[0]}"
                )
            scores = arr.astype(np.float32, copy=False)
        else:
            raise ValueError(
                f"matcher '{name}' scores must be either matrix (N,N) or vector (n_pairs,), got {arr.shape}"
            )
        lookup_s = time.perf_counter() - t0

        runtime_s = None
        if matcher_runtime_seconds is not None and name in matcher_runtime_seconds:
            runtime_s = float(matcher_runtime_seconds[name])

        results[str(name)] = evaluate_pair_scores(
            scores,
            y,
            matcher_runtime_seconds=runtime_s,
            score_lookup_seconds=lookup_s,
        )
    return results


__all__ = [
    "build_pair_benchmark_set",
    "save_pair_benchmark",
    "load_pair_benchmark",
    "pair_labels_from_pairs",
    "pair_scores_from_matrix",
    "score_distribution_summary",
    "evaluate_pair_scores",
    "evaluate_pair_benchmark",
]
