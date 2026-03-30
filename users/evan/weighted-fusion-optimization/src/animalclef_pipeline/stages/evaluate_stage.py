from __future__ import annotations

from sklearn.metrics import adjusted_rand_score

from ..eval import bcubed_f1, cluster_size_stats, pairwise_f1, singleton_rate
from .cluster_stage import FittedClusteringModel
from .fuse_stage import FittedFusionModel


def compute_validation_metrics(
    *,
    y_true_int,
    y_pred,
    clustering_model: FittedClusteringModel,
    fusion_model: FittedFusionModel,
    nested_info: dict[str, object],
) -> dict[str, object]:
    ari_final = adjusted_rand_score(y_true_int, y_pred)
    backend_ari_key = f"ari_{clustering_model.backend}"
    tuning_score = float(clustering_model.tuning_score)
    p_pair, r_pair, f1_pair = pairwise_f1(y_true_int, y_pred)
    p_b3, r_b3, f1_b3 = bcubed_f1(y_true_int, y_pred)
    size_stats = cluster_size_stats(y_pred)

    out: dict[str, object] = {
        backend_ari_key: float(ari_final),
        "ari_selected": float(ari_final),
        "clustering_tuning_score": tuning_score,
        f"{backend_ari_key}_tuning_score": tuning_score,
        "pairwise_precision": float(p_pair),
        "pairwise_recall": float(r_pair),
        "pairwise_f1": float(f1_pair),
        "bcubed_precision": float(p_b3),
        "bcubed_recall": float(r_b3),
        "bcubed_f1": float(f1_b3),
        "pred_n_clusters": int(size_stats["n_clusters"]),
        "pred_n_singleton_clusters": int(size_stats["n_singleton_clusters"]),
        "pred_singleton_rate": float(singleton_rate(y_pred)),
        "pred_cluster_size_min": float(size_stats["cluster_size_min"]),
        "pred_cluster_size_median": float(size_stats["cluster_size_median"]),
        "pred_cluster_size_max": float(size_stats["cluster_size_max"]),
        "pred_cluster_size_top10": list(size_stats["cluster_size_top10"]),
        "nested_tuning_enabled": bool(nested_info.get("enabled", False)),
        "nested_tuning_applied": bool(nested_info.get("applied", False)),
        "nested_fit_size": int(nested_info.get("fit_size", 0)),
        "nested_eval_size": int(nested_info.get("eval_size", 0)),
        "nested_reason": str(nested_info.get("reason", "")),
    }
    if clustering_model.backend == "agglo":
        out["agglo_threshold"] = float(clustering_model.params.get("threshold", 0.0))
    if clustering_model.backend == "components":
        out["components_threshold"] = float(clustering_model.params.get("threshold", 0.0))
    if fusion_model.method == "linear":
        out["fusion_objective_score"] = float(fusion_model.objective_score)
        out["fusion_objective_backend"] = str(clustering_model.backend)
        out["fusion_optimizer"] = str(fusion_model.optimizer or "")
        if clustering_model.backend == "agglo" and str(fusion_model.optimizer or "") == "powell":
            out["ari_agglo_tuned"] = float(fusion_model.objective_score)
    return out


__all__ = ["compute_validation_metrics"]
