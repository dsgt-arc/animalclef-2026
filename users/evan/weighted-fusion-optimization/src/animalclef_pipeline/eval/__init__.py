"""Evaluation metrics, diagnostics, reports, and plotting helpers."""

from .calibration_eval import brier_score, calibration_curve_data, expected_calibration_error
from .graph_diagnostics import bridge_risk_count, cross_identity_edge_rate, graph_edge_diagnostics
from .metrics import (
    bcubed_f1,
    cluster_size_stats,
    clustering_metrics,
    merge_split_diagnostics,
    pairwise_f1,
    recall_at_k,
    singleton_rate,
)
from .pair_benchmark import (
    build_pair_benchmark_set,
    evaluate_pair_benchmark,
    evaluate_pair_scores,
    load_pair_benchmark,
    pair_labels_from_pairs,
    pair_scores_from_matrix,
    save_pair_benchmark,
    score_distribution_summary,
)
from .plots import plot_cluster_size_hist, plot_similarity_score_hist
from .reports import build_failure_case_bundle, summarize_failure_cases

__all__ = [
    "pairwise_f1",
    "bcubed_f1",
    "recall_at_k",
    "singleton_rate",
    "cluster_size_stats",
    "expected_calibration_error",
    "brier_score",
    "calibration_curve_data",
    "cross_identity_edge_rate",
    "bridge_risk_count",
    "graph_edge_diagnostics",
    "build_pair_benchmark_set",
    "save_pair_benchmark",
    "load_pair_benchmark",
    "pair_labels_from_pairs",
    "pair_scores_from_matrix",
    "score_distribution_summary",
    "evaluate_pair_scores",
    "evaluate_pair_benchmark",
    "merge_split_diagnostics",
    "clustering_metrics",
    "build_failure_case_bundle",
    "summarize_failure_cases",
    "plot_cluster_size_hist",
    "plot_similarity_score_hist",
]
