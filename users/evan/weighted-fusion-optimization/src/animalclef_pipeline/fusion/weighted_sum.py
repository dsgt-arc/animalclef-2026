from __future__ import annotations
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

from ..cluster import tune_clustering_backend


def symmetrize_and_fill(sim: np.ndarray, fill_value: float = 0.0, diag_value: float = 1.0) -> np.ndarray:
    out = np.maximum(sim, sim.T)
    out[~np.isfinite(out)] = fill_value
    np.fill_diagonal(out, diag_value)
    return out.astype(np.float32)


def normalize_local_matrix(mat: np.ndarray, method: str) -> np.ndarray:
    normalized = str(method).strip().lower()
    arr = np.asarray(mat, dtype=np.float32).copy()
    if normalized in {"", "none", "off"}:
        return arr

    finite = np.isfinite(arr)
    if not finite.any():
        return arr

    if normalized == "minmax":
        lo = float(np.nanmin(arr[finite]))
        hi = float(np.nanmax(arr[finite]))
        if hi <= lo + 1e-12:
            arr[finite] = 0.0
        else:
            arr[finite] = (arr[finite] - lo) / (hi - lo)
        return arr

    if normalized == "rank":
        out = np.full_like(arr, np.nan, dtype=np.float32)
        n = int(arr.shape[0])
        for i in range(n):
            row = arr[i].copy()
            if i < row.shape[0]:
                row[i] = np.nan
            finite_idx = np.where(np.isfinite(row))[0]
            if len(finite_idx) == 0:
                if i < out.shape[1]:
                    out[i, i] = 0.0
                continue
            vals = row[finite_idx]
            if len(vals) > 1:
                ranks = rankdata(vals, method="average").astype(np.float32) - 1.0
                scaled = ranks / float(len(vals) - 1)
            else:
                scaled = np.zeros((1,), dtype=np.float32)
            out[i, finite_idx] = scaled.astype(np.float32)
            if i < out.shape[1]:
                out[i, i] = 0.0
        return out

    raise ValueError(
        f"Unsupported local normalization method '{method}'. "
        "Use one of: none, minmax, rank."
    )


def combine_global_local(
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    weights: dict[str, float],
    alpha: float,
    local_score_normalization: str = "none",
) -> np.ndarray:
    if not channel_matrices:
        return symmetrize_and_fill(global_sim01)

    names = sorted(channel_matrices)
    normalized_mats = {
        name: normalize_local_matrix(channel_matrices[name], local_score_normalization)
        for name in names
    }
    stacked = np.stack([normalized_mats[k] for k in names], axis=0)
    computed = np.any(np.isfinite(stacked), axis=0)

    local_fused = np.zeros_like(global_sim01, dtype=np.float32)
    weight_sum = np.zeros_like(global_sim01, dtype=np.float32)
    for name in names:
        w = float(weights.get(name, 1.0 / max(1, len(names))))
        mat = normalized_mats[name].astype(np.float32).copy()
        valid = np.isfinite(mat)
        mat[~valid] = 0.0
        local_fused += w * mat
        weight_sum += w * valid.astype(np.float32)

    safe = np.where(weight_sum > 0, weight_sum, 1.0)
    local_fused = local_fused / safe

    out = global_sim01.astype(np.float32).copy()
    out[computed] = (1.0 - alpha) * out[computed] + alpha * local_fused[computed]
    return symmetrize_and_fill(out)


@dataclass
class LinearFusionOptimizationResult:
    weights: dict[str, float] = field(default_factory=dict)
    alpha: float = 0.0
    objective_score: float = 0.0
    objective_params: dict[str, object] = field(default_factory=dict)
    optimizer: str = "powell"


def _resolve_alpha_bounds(alpha_initial: float, alpha_min: float, alpha_max: float) -> tuple[float, float]:
    alpha_lo = float(min(alpha_min, alpha_max))
    alpha_hi = float(max(alpha_min, alpha_max))
    if np.isclose(alpha_lo, alpha_hi):
        alpha_hi = alpha_lo + 1e-6
    alpha_initial = float(np.clip(alpha_initial, alpha_lo, alpha_hi))
    return alpha_initial, alpha_lo, alpha_hi


def _resolve_weight_floor(weight_floor: float, n_channels: int) -> float:
    floor = max(0.0, float(weight_floor))
    max_floor = (1.0 - 1e-6) / max(1, int(n_channels))
    return min(floor, max_floor)


def _simplex_from_logits(raw_w: np.ndarray, *, floor: float) -> np.ndarray:
    centered = np.asarray(raw_w, dtype=np.float64) - float(np.max(raw_w))
    weights = np.exp(centered)
    weights = weights / max(float(np.sum(weights)), 1e-12)
    if floor > 0.0:
        n = int(weights.shape[0])
        weights = floor + (1.0 - floor * n) * weights
        weights = weights / max(float(np.sum(weights)), 1e-12)
    return weights.astype(np.float64, copy=False)


def _score_linear_fusion(
    *,
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    names: list[str],
    weights: np.ndarray,
    alpha: float,
    labels_int: np.ndarray,
    clustering_cfg: Any,
    connectivity: csr_matrix | None,
    local_score_normalization: str,
) -> tuple[float, dict[str, object]]:
    weight_dict = {name: float(weights[i]) for i, name in enumerate(names)}
    combined = combine_global_local(
        global_sim01,
        channel_matrices,
        weight_dict,
        alpha,
        local_score_normalization=local_score_normalization,
    )
    score, params = tune_clustering_backend(
        sim01=combined,
        labels_int=labels_int,
        cfg=clustering_cfg,
        connectivity=connectivity,
    )
    return float(score), dict(params)


def optimize_linear_fusion(
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    labels_int: np.ndarray,
    clustering_cfg: Any,
    optimizer: str,
    alpha_initial: float,
    optimize_alpha: bool,
    alpha_min: float,
    alpha_max: float,
    weight_floor: float,
    entropy_reg: float,
    seed: int,
    num_restarts: int = 2,
    random_search_samples: int = 128,
    de_maxiter: int = 40,
    de_popsize: int = 12,
    de_polish: bool = False,
    connectivity: csr_matrix | None = None,
    local_score_normalization: str = "none",
) -> LinearFusionOptimizationResult:
    optimizer_name = str(optimizer).strip().lower()
    if optimizer_name not in {"powell", "random_dirichlet", "differential_evolution"}:
        raise ValueError(
            f"Unsupported linear fusion optimizer '{optimizer}'. "
            "Use one of: powell, random_dirichlet, differential_evolution."
        )

    alpha_initial, alpha_lo, alpha_hi = _resolve_alpha_bounds(alpha_initial, alpha_min, alpha_max)
    if not channel_matrices:
        best_score, best_params = tune_clustering_backend(
            sim01=global_sim01,
            labels_int=labels_int,
            cfg=clustering_cfg,
            connectivity=connectivity,
        )
        return LinearFusionOptimizationResult(
            weights={},
            alpha=alpha_initial,
            objective_score=float(best_score),
            objective_params=dict(best_params),
            optimizer=optimizer_name,
        )

    names = sorted(channel_matrices)
    n = len(names)
    floor = _resolve_weight_floor(weight_floor, n)
    entropy_lambda = max(0.0, float(entropy_reg))
    n_starts = max(1, int(num_restarts))
    rng = np.random.default_rng(int(seed))

    def unpack(params: np.ndarray) -> tuple[np.ndarray, float]:
        w = _simplex_from_logits(params[:n], floor=floor)
        if optimize_alpha:
            alpha = float(np.clip(params[n], alpha_lo, alpha_hi))
        else:
            alpha = float(alpha_initial)
        return w, alpha

    def objective_value(params: np.ndarray) -> tuple[float, float, dict[str, object]]:
        w, alpha = unpack(params)
        score, params_out = _score_linear_fusion(
            global_sim01=global_sim01,
            channel_matrices=channel_matrices,
            names=names,
            weights=w,
            alpha=alpha,
            labels_int=labels_int,
            clustering_cfg=clustering_cfg,
            connectivity=connectivity,
            local_score_normalization=local_score_normalization,
        )
        entropy = -float(np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
        return float(score) + entropy_lambda * entropy, float(score), params_out

    def objective(params: np.ndarray) -> float:
        value, _, _ = objective_value(params)
        return -value

    def build_result(best_params: np.ndarray) -> LinearFusionOptimizationResult:
        w, alpha = unpack(best_params)
        best_score, best_cluster_params = _score_linear_fusion(
            global_sim01=global_sim01,
            channel_matrices=channel_matrices,
            names=names,
            weights=w,
            alpha=alpha,
            labels_int=labels_int,
            clustering_cfg=clustering_cfg,
            connectivity=connectivity,
            local_score_normalization=local_score_normalization,
        )
        weight_dict = {name: float(w[i]) for i, name in enumerate(names)}
        return LinearFusionOptimizationResult(
            weights=weight_dict,
            alpha=float(alpha),
            objective_score=float(best_score),
            objective_params=best_cluster_params,
            optimizer=optimizer_name,
        )

    n_params = n + (1 if optimize_alpha else 0)
    x0 = np.zeros(n_params, dtype=np.float64)
    if optimize_alpha:
        x0[-1] = float(alpha_initial)

    if optimizer_name == "random_dirichlet":
        n_samples = max(1, int(random_search_samples))
        best_value = -np.inf
        best_params = x0.copy()
        starts: list[np.ndarray] = [x0.copy()]
        for _ in range(n_samples - 1):
            sampled_weights = rng.dirichlet(np.ones(n, dtype=np.float64))
            sampled_logits = np.log(np.clip(sampled_weights, 1e-12, 1.0))
            candidate = np.zeros(n_params, dtype=np.float64)
            candidate[:n] = sampled_logits
            if optimize_alpha:
                candidate[n] = float(rng.uniform(alpha_lo, alpha_hi))
            starts.append(candidate)
        for candidate in starts:
            value, _, _ = objective_value(candidate)
            if value > best_value:
                best_value = float(value)
                best_params = np.asarray(candidate, dtype=np.float64)
        return build_result(best_params)

    if optimizer_name == "differential_evolution":
        bounds: list[tuple[float, float]] = [(-6.0, 6.0)] * n
        if optimize_alpha:
            bounds.append((alpha_lo, alpha_hi))
        result = differential_evolution(
            objective,
            bounds=bounds,
            maxiter=max(1, int(de_maxiter)),
            popsize=max(2, int(de_popsize)),
            polish=bool(de_polish),
            seed=int(seed),
            updating="deferred",
        )
        best_params = np.asarray(result.x if result.x is not None else x0, dtype=np.float64)
        return build_result(best_params)

    starts = [x0]
    for _ in range(n_starts - 1):
        x = rng.normal(loc=0.0, scale=0.35, size=n_params)
        if optimize_alpha:
            x[-1] = float(rng.uniform(alpha_lo, alpha_hi))
        starts.append(x.astype(np.float64))

    best_obj = np.inf
    best_params = x0.copy()
    for start in starts:
        result = minimize(objective, start, method="Powell", options={"maxiter": 200, "disp": False})
        if result.x is None:
            continue
        obj = float(result.fun) if np.isfinite(result.fun) else float(objective(result.x))
        if obj < best_obj:
            best_obj = obj
            best_params = np.asarray(result.x, dtype=np.float64)
    return build_result(best_params)


def optimize_weights_powell(
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    labels_int: np.ndarray,
    threshold_grid: list[float],
    alpha_initial: float,
    optimize_alpha: bool,
    alpha_min: float,
    alpha_max: float,
    weight_floor: float,
    entropy_reg: float,
    num_restarts: int,
    seed: int,
    connectivity: csr_matrix | None = None,
    local_score_normalization: str = "none",
) -> tuple[dict[str, float], float, float, dict[str, object]]:
    clustering_cfg = SimpleNamespace(
        method="agglo",
        agglo_threshold_grid=list(threshold_grid),
    )
    result = optimize_linear_fusion(
        global_sim01=global_sim01,
        channel_matrices=channel_matrices,
        labels_int=labels_int,
        clustering_cfg=clustering_cfg,
        optimizer="powell",
        alpha_initial=alpha_initial,
        optimize_alpha=optimize_alpha,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        weight_floor=weight_floor,
        entropy_reg=entropy_reg,
        num_restarts=num_restarts,
        seed=seed,
        connectivity=connectivity,
        local_score_normalization=local_score_normalization,
    )
    return result.weights, result.alpha, result.objective_score, result.objective_params


__all__ = [
    "LinearFusionOptimizationResult",
    "symmetrize_and_fill",
    "normalize_local_matrix",
    "combine_global_local",
    "optimize_linear_fusion",
    "optimize_weights_powell",
]
