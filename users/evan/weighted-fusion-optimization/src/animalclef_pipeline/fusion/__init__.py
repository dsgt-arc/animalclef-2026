"""Fusion methods for combining global and local similarity channels."""

from .logistic import (
    LogisticEdgeModel,
    build_pair_feature_matrix,
    fit_logistic_edge_model,
    labels_from_pairs,
    predict_logistic_matrix,
)
from .weighted_sum import (
    LinearFusionOptimizationResult,
    combine_global_local,
    optimize_linear_fusion,
    optimize_weights_powell,
    symmetrize_and_fill,
)
from .xgboost import XGBoostEdgeModel, fit_xgboost_edge_model, predict_xgboost_matrix

__all__ = [
    "symmetrize_and_fill",
    "combine_global_local",
    "LinearFusionOptimizationResult",
    "optimize_linear_fusion",
    "optimize_weights_powell",
    "LogisticEdgeModel",
    "build_pair_feature_matrix",
    "labels_from_pairs",
    "fit_logistic_edge_model",
    "predict_logistic_matrix",
    "XGBoostEdgeModel",
    "fit_xgboost_edge_model",
    "predict_xgboost_matrix",
]
