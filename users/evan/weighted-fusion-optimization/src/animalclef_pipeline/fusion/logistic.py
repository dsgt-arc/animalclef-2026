from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from .weighted_sum import symmetrize_and_fill


@dataclass
class LogisticEdgeModel:
    feature_names: list[str]
    model: LogisticRegression
    add_missing_indicators: bool = True

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1].astype(np.float32)


def build_pair_feature_matrix(
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    pairs: list[tuple[int, int]],
    *,
    add_missing_indicators: bool = True,
) -> tuple[np.ndarray, list[str]]:
    names = sorted(channel_matrices)
    feature_names = ["global"]
    if add_missing_indicators:
        for name in names:
            feature_names.extend([name, f"{name}_isfinite"])
    else:
        feature_names.extend(names)

    x = np.zeros((len(pairs), len(feature_names)), dtype=np.float32)
    for r, (i, j) in enumerate(pairs):
        col = 0
        x[r, col] = float(global_sim01[i, j]) if np.isfinite(global_sim01[i, j]) else 0.0
        col += 1
        for name in names:
            score = channel_matrices[name][i, j]
            finite = bool(np.isfinite(score))
            x[r, col] = float(score) if finite else 0.0
            col += 1
            if add_missing_indicators:
                x[r, col] = 1.0 if finite else 0.0
                col += 1

    return x, feature_names


def labels_from_pairs(labels: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    y = np.zeros((len(pairs),), dtype=np.int32)
    labels_s = labels.astype(str)
    for r, (i, j) in enumerate(pairs):
        y[r] = 1 if labels_s[i] == labels_s[j] else 0
    return y


def fit_logistic_edge_model(
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    pairs: list[tuple[int, int]],
    labels: np.ndarray,
    *,
    c: float = 1.0,
    max_iter: int = 1000,
    class_weight: str | dict[int, float] | None = "balanced",
    add_missing_indicators: bool = True,
) -> LogisticEdgeModel | None:
    if not pairs:
        return None

    x, feature_names = build_pair_feature_matrix(
        global_sim01,
        channel_matrices,
        pairs,
        add_missing_indicators=add_missing_indicators,
    )
    y = labels_from_pairs(labels, pairs)
    if len(np.unique(y)) < 2:
        return None

    model = LogisticRegression(
        C=float(c),
        max_iter=int(max_iter),
        solver="lbfgs",
        class_weight=class_weight,
        random_state=0,
    )
    model.fit(x, y)
    return LogisticEdgeModel(
        feature_names=feature_names,
        model=model,
        add_missing_indicators=add_missing_indicators,
    )


def predict_logistic_matrix(
    edge_model: LogisticEdgeModel,
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    *,
    pairs: list[tuple[int, int]] | None = None,
    fill_value: float = 0.0,
    diag_value: float = 1.0,
) -> np.ndarray:
    n = int(global_sim01.shape[0])
    if pairs is None:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    x, _ = build_pair_feature_matrix(
        global_sim01,
        channel_matrices,
        pairs,
        add_missing_indicators=edge_model.add_missing_indicators,
    )
    p = edge_model.predict_proba(x)

    # Learned edge models are often evaluated only on shortlisted pairs.
    # Preserve the global similarity outside that subset so unscored pairs
    # do not collapse to artificial zero-similarity edges.
    out = np.asarray(global_sim01, dtype=np.float32).copy()
    out[~np.isfinite(out)] = float(fill_value)
    for idx, (i, j) in enumerate(pairs):
        out[i, j] = float(p[idx])
        out[j, i] = float(p[idx])
    np.fill_diagonal(out, diag_value)
    return symmetrize_and_fill(out, fill_value=fill_value, diag_value=diag_value)


__all__ = [
    "LogisticEdgeModel",
    "build_pair_feature_matrix",
    "labels_from_pairs",
    "fit_logistic_edge_model",
    "predict_logistic_matrix",
]
