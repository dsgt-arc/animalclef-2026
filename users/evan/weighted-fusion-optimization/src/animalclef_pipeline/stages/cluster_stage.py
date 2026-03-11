from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..cluster import (
    cluster_with_backend,
    normalize_clustering_method,
    tune_clustering_backend,
)


@dataclass
class FittedClusteringModel:
    backend: str
    params: dict[str, object] = field(default_factory=dict)
    tuning_score: float = 0.0


def fit_clustering_model(
    *,
    sim01: np.ndarray,
    labels_int: np.ndarray,
    clustering_cfg,
    connectivity,
) -> FittedClusteringModel:
    backend = normalize_clustering_method(clustering_cfg.method)
    score, params = tune_clustering_backend(
        sim01=sim01,
        labels_int=labels_int,
        cfg=clustering_cfg,
        connectivity=connectivity,
    )
    return FittedClusteringModel(
        backend=backend,
        params=params,
        tuning_score=float(score),
    )


def predict_clusters(
    model: FittedClusteringModel,
    *,
    sim01: np.ndarray,
    connectivity,
) -> np.ndarray:
    return cluster_with_backend(
        sim01=sim01,
        method=model.backend,
        params=model.params,
        connectivity=connectivity,
    )


__all__ = ["FittedClusteringModel", "fit_clustering_model", "predict_clusters"]
