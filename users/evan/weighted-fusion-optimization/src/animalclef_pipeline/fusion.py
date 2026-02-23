from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .cluster_agglo import tune_agglo_threshold


def symmetrize_and_fill(sim: np.ndarray, fill_value: float = 0.0, diag_value: float = 1.0) -> np.ndarray:
    out = np.maximum(sim, sim.T)
    out[~np.isfinite(out)] = fill_value
    np.fill_diagonal(out, diag_value)
    return out.astype(np.float32)


def combine_global_local(
    global_sim01: np.ndarray,
    channel_matrices: dict[str, np.ndarray],
    weights: dict[str, float],
    alpha: float,
) -> np.ndarray:
    if not channel_matrices:
        return symmetrize_and_fill(global_sim01)

    names = sorted(channel_matrices)
    stacked = np.stack([channel_matrices[k] for k in names], axis=0)
    computed = np.any(np.isfinite(stacked), axis=0)

    local_fused = np.zeros_like(global_sim01, dtype=np.float32)
    weight_sum = np.zeros_like(global_sim01, dtype=np.float32)
    for name in names:
        w = float(weights.get(name, 1.0 / max(1, len(names))))
        mat = channel_matrices[name].astype(np.float32).copy()
        valid = np.isfinite(mat)
        mat[~valid] = 0.0
        local_fused += w * mat
        weight_sum += w * valid.astype(np.float32)

    safe = np.where(weight_sum > 0, weight_sum, 1.0)
    local_fused = local_fused / safe

    out = global_sim01.astype(np.float32).copy()
    out[computed] = (1.0 - alpha) * out[computed] + alpha * local_fused[computed]
    return symmetrize_and_fill(out)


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
) -> tuple[dict[str, float], float, float, float]:
    if not channel_matrices:
        best_ari, best_thr = tune_agglo_threshold(
            global_sim01,
            labels_int,
            threshold_grid,
            connectivity=connectivity,
        )
        return {}, alpha_initial, best_ari, best_thr

    names = sorted(channel_matrices)
    n = len(names)
    alpha_lo = float(min(alpha_min, alpha_max))
    alpha_hi = float(max(alpha_min, alpha_max))
    if np.isclose(alpha_lo, alpha_hi):
        alpha_hi = alpha_lo + 1e-6

    floor = max(0.0, float(weight_floor))
    max_floor = (1.0 - 1e-6) / n
    floor = min(floor, max_floor)
    entropy_lambda = max(0.0, float(entropy_reg))
    n_starts = max(1, int(num_restarts))
    rng = np.random.default_rng(int(seed))

    def unpack(params: np.ndarray) -> tuple[np.ndarray, float]:
        raw_w = params[:n]
        w = np.exp(raw_w - raw_w.max())
        w = w / w.sum()
        if floor > 0.0:
            w = floor + (1.0 - floor * n) * w
            w = w / w.sum()
        if optimize_alpha:
            alpha = float(np.clip(params[n], alpha_lo, alpha_hi))
        else:
            alpha = float(np.clip(alpha_initial, alpha_lo, alpha_hi))
        return w, alpha

    def objective(params: np.ndarray) -> float:
        w, alpha = unpack(params)
        weight_dict = {name: float(w[i]) for i, name in enumerate(names)}
        combined = combine_global_local(global_sim01, channel_matrices, weight_dict, alpha)
        ari, _ = tune_agglo_threshold(
            combined,
            labels_int,
            threshold_grid,
            connectivity=connectivity,
        )
        entropy = -float(np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
        return -(float(ari) + entropy_lambda * entropy)

    n_params = n + (1 if optimize_alpha else 0)
    x0 = np.zeros(n_params, dtype=np.float64)
    if optimize_alpha:
        x0[-1] = float(np.clip(alpha_initial, alpha_lo, alpha_hi))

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

    w, alpha = unpack(best_params)
    weight_dict = {name: float(w[i]) for i, name in enumerate(names)}
    combined = combine_global_local(global_sim01, channel_matrices, weight_dict, alpha)
    best_ari, best_thr = tune_agglo_threshold(
        combined,
        labels_int,
        threshold_grid,
        connectivity=connectivity,
    )
    return weight_dict, alpha, best_ari, best_thr
