from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .logistic import build_pair_feature_matrix, labels_from_pairs
from .weighted_sum import symmetrize_and_fill


def _get_xgb_classifier_cls() -> Any:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # pragma: no cover - import depends on optional dependency.
        raise ImportError(
            "xgboost is required for XGBoost edge fusion. "
            "Install it with `pip install xgboost` or add it to your environment."
        ) from exc
    return XGBClassifier


@dataclass
class XGBoostEdgeModel:
    feature_names: list[str]
    model: Any
    add_missing_indicators: bool = True

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1].astype(np.float32)


def fit_xgboost_edge_model(
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    pairs: list[tuple[int, int]],
    labels: np.ndarray,
    *,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.9,
    colsample_bytree: float = 0.9,
    reg_lambda: float = 1.0,
    add_missing_indicators: bool = True,
    random_state: int = 0,
) -> XGBoostEdgeModel | None:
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

    XGBClassifier = _get_xgb_classifier_cls()
    model = XGBClassifier(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        learning_rate=float(learning_rate),
        subsample=float(subsample),
        colsample_bytree=float(colsample_bytree),
        reg_lambda=float(reg_lambda),
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=int(random_state),
        n_jobs=1,
        tree_method="hist",
    )
    model.fit(x, y)
    return XGBoostEdgeModel(
        feature_names=feature_names,
        model=model,
        add_missing_indicators=add_missing_indicators,
    )


def predict_xgboost_matrix(
    edge_model: XGBoostEdgeModel,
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
    "XGBoostEdgeModel",
    "fit_xgboost_edge_model",
    "predict_xgboost_matrix",
]
