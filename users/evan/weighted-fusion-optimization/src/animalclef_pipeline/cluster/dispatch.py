from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from .agglo import cluster_with_agglomerative, tune_agglo_threshold
from .components import cluster_with_connected_components, tune_components_threshold
from .hdbscan import cluster_with_hdbscan, tune_hdbscan_params
from .leiden import cluster_with_leiden, tune_leiden_resolution

SUPPORTED_CLUSTERING_METHODS = {
    "agglo",
    "agglomerative",
    "components",
    "connected_components",
    "connected-components",
    "cc",
    "hdbscan",
    "leiden",
}


def normalize_clustering_method(method: str) -> str:
    value = str(method).strip().lower()
    if value == "agglomerative":
        value = "agglo"
    if value in {"connected_components", "connected-components", "cc"}:
        value = "components"
    if value not in SUPPORTED_CLUSTERING_METHODS:
        supported = ", ".join(sorted(SUPPORTED_CLUSTERING_METHODS))
        raise ValueError(f"Unsupported clustering.method='{method}'. Supported values: {supported}")
    return value


def default_cluster_params(cfg: Any) -> dict[str, object]:
    method = normalize_clustering_method(getattr(cfg, "method", "agglo"))
    if method == "agglo":
        grid = list(getattr(cfg, "agglo_threshold_grid", []))
        if not grid:
            raise ValueError("clustering.agglo_threshold_grid must not be empty.")
        return {"threshold": float(grid[0])}

    if method == "components":
        grid = list(getattr(cfg, "components_threshold_grid", []))
        if not grid:
            grid = list(getattr(cfg, "agglo_threshold_grid", []))
        if not grid:
            raise ValueError(
                "clustering.components_threshold_grid must not be empty "
                "(or provide clustering.agglo_threshold_grid fallback)."
            )
        return {"threshold": float(grid[0])}

    if method == "hdbscan":
        min_cluster_size_grid = list(getattr(cfg, "hdbscan_min_cluster_size_grid", []))
        if not min_cluster_size_grid:
            raise ValueError("clustering.hdbscan_min_cluster_size_grid must not be empty.")
        min_samples_grid = list(getattr(cfg, "hdbscan_min_samples_grid", [None]))
        selection_methods = list(getattr(cfg, "hdbscan_cluster_selection_methods", ["eom"]))
        return {
            "min_cluster_size": int(min_cluster_size_grid[0]),
            "min_samples": min_samples_grid[0],
            "cluster_selection_method": str(selection_methods[0]),
            "allow_single_cluster": bool(getattr(cfg, "hdbscan_allow_single_cluster", False)),
        }

    resolution_grid = list(getattr(cfg, "leiden_resolution_grid", []))
    if not resolution_grid:
        raise ValueError("clustering.leiden_resolution_grid must not be empty.")
    return {
        "resolution": float(resolution_grid[0]),
        "objective_function": str(getattr(cfg, "leiden_objective_function", "modularity")),
        "n_iterations": int(getattr(cfg, "leiden_n_iterations", 2)),
        "beta": float(getattr(cfg, "leiden_beta", 0.01)),
        "min_edge_weight": float(getattr(cfg, "leiden_min_edge_weight", 0.0)),
        "use_connectivity_graph": bool(getattr(cfg, "leiden_use_connectivity_graph", True)),
    }


def tune_clustering_backend(
    sim01: np.ndarray,
    labels_int: np.ndarray,
    cfg: Any,
    connectivity: csr_matrix | None = None,
) -> tuple[float, dict[str, object]]:
    method = normalize_clustering_method(getattr(cfg, "method", "agglo"))
    if method == "agglo":
        ari, thr = tune_agglo_threshold(
            sim01=sim01,
            labels_int=labels_int,
            grid=list(getattr(cfg, "agglo_threshold_grid", [])),
            connectivity=connectivity,
        )
        return float(ari), {"threshold": float(thr)}

    if method == "components":
        grid = list(getattr(cfg, "components_threshold_grid", []))
        if not grid:
            grid = list(getattr(cfg, "agglo_threshold_grid", []))
        ari, thr = tune_components_threshold(
            sim01=sim01,
            labels_int=labels_int,
            grid=[float(x) for x in grid],
            connectivity=connectivity,
        )
        return float(ari), {"threshold": float(thr)}

    if method == "hdbscan":
        return tune_hdbscan_params(
            sim01=sim01,
            labels_int=labels_int,
            min_cluster_size_grid=[int(x) for x in list(getattr(cfg, "hdbscan_min_cluster_size_grid", []))],
            min_samples_grid=list(getattr(cfg, "hdbscan_min_samples_grid", [None])),
            cluster_selection_methods=[str(x) for x in list(getattr(cfg, "hdbscan_cluster_selection_methods", ["eom"]))],
            allow_single_cluster=bool(getattr(cfg, "hdbscan_allow_single_cluster", False)),
        )

    use_connectivity = bool(getattr(cfg, "leiden_use_connectivity_graph", True))
    effective_connectivity = connectivity if use_connectivity else None
    ari, params = tune_leiden_resolution(
        sim01=sim01,
        labels_int=labels_int,
        resolution_grid=[float(x) for x in list(getattr(cfg, "leiden_resolution_grid", []))],
        connectivity=effective_connectivity,
        objective_function=str(getattr(cfg, "leiden_objective_function", "modularity")),
        n_iterations=int(getattr(cfg, "leiden_n_iterations", 2)),
        beta=float(getattr(cfg, "leiden_beta", 0.01)),
        min_edge_weight=float(getattr(cfg, "leiden_min_edge_weight", 0.0)),
    )
    params["use_connectivity_graph"] = use_connectivity
    return float(ari), params


def cluster_with_backend(
    sim01: np.ndarray,
    method: str,
    params: dict[str, object],
    connectivity: csr_matrix | None = None,
) -> np.ndarray:
    normalized = normalize_clustering_method(method)

    if normalized == "agglo":
        threshold = float(params.get("threshold", 0.5))
        return cluster_with_agglomerative(sim01, threshold=threshold, connectivity=connectivity)

    if normalized == "components":
        threshold = float(params.get("threshold", 0.5))
        return cluster_with_connected_components(sim01, threshold=threshold, connectivity=connectivity)

    if normalized == "hdbscan":
        return cluster_with_hdbscan(
            sim01=sim01,
            min_cluster_size=int(params.get("min_cluster_size", 5)),
            min_samples=params.get("min_samples"),
            cluster_selection_method=str(params.get("cluster_selection_method", "eom")),
            allow_single_cluster=bool(params.get("allow_single_cluster", False)),
        )

    use_connectivity = bool(params.get("use_connectivity_graph", True))
    effective_connectivity = connectivity if use_connectivity else None
    return cluster_with_leiden(
        sim01=sim01,
        resolution=float(params.get("resolution", 1.0)),
        connectivity=effective_connectivity,
        objective_function=str(params.get("objective_function", "modularity")),
        n_iterations=int(params.get("n_iterations", 2)),
        beta=float(params.get("beta", 0.01)),
        min_edge_weight=float(params.get("min_edge_weight", 0.0)),
    )
