from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from ..config import resolve_fusion_method_optimizer
from ..fusion import (
    combine_global_local,
    fit_logistic_edge_model,
    fit_xgboost_edge_model,
    optimize_linear_fusion,
    predict_logistic_matrix,
    predict_xgboost_matrix,
)
from ..logging import log as _log


@dataclass
class FittedFusionModel:
    method: str
    alpha: float
    optimizer: str | None = None
    local_score_normalization: str = "none"
    weights: dict[str, float] = field(default_factory=dict)
    edge_model: Any | None = None
    objective_score: float = 0.0
    objective_params: dict[str, object] = field(default_factory=dict)


def resolve_logistic_class_weight(value: str | None) -> str | dict[int, float] | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"", "none", "null", "off"}:
        return None
    if normalized == "balanced":
        return "balanced"
    raise ValueError(
        "fusion.logistic_class_weight must be one of: null/none, balanced. "
        f"Got: {value!r}"
    )


def resolve_local_score_normalization(cfg, *, ds_name: str) -> str:
    requested = str(cfg.fusion.uncalibrated_local_normalization).strip().lower()
    calibration_method = str(cfg.calibration.method).strip().lower()
    calibration_disabled = calibration_method in {"", "none", "off", "disabled"}
    if calibration_disabled:
        return requested
    if requested not in {"", "none", "off"}:
        _log(
            f"[{ds_name}] Ignoring fusion.uncalibrated_local_normalization={requested!r} "
            f"because calibration.method={cfg.calibration.method!r}."
        )
    return "none"


def fit_fusion_model(
    *,
    ds_name: str,
    cfg,
    backend: str,
    global_sim: np.ndarray,
    local_sims: dict[str, np.ndarray],
    pairs: list[tuple[int, int]],
    labels: np.ndarray,
    labels_int: np.ndarray,
    connectivity,
) -> tuple[FittedFusionModel, np.ndarray]:
    method, optimizer = resolve_fusion_method_optimizer(
        cfg.fusion.method,
        cfg.fusion.optimizer,
    )
    local_score_normalization = resolve_local_score_normalization(cfg, ds_name=ds_name)
    model = FittedFusionModel(
        method=method,
        alpha=float(cfg.fusion.alpha_initial),
        optimizer=optimizer,
        local_score_normalization=local_score_normalization,
    )

    if not local_sims:
        _log("No local channels produced validation scores; using global-only clustering.")
        return model, global_sim

    if method == "linear":
        _log(
            f"[{ds_name}] Optimizing linear fusion weights over {len(local_sims)} local channels "
            f"for clustering.method={backend} with optimizer={optimizer}"
        )
        t0 = time.perf_counter()
        objective_connectivity = connectivity if cfg.fusion.use_connectivity_in_objective else None
        result = optimize_linear_fusion(
            global_sim01=global_sim,
            channel_matrices=local_sims,
            labels_int=labels_int,
            clustering_cfg=cfg.clustering,
            optimizer=optimizer or "powell",
            alpha_initial=cfg.fusion.alpha_initial,
            optimize_alpha=cfg.fusion.optimize_alpha,
            alpha_min=cfg.fusion.alpha_min,
            alpha_max=cfg.fusion.alpha_max,
            weight_floor=cfg.fusion.weight_floor,
            entropy_reg=cfg.fusion.entropy_reg,
            num_restarts=cfg.fusion.num_restarts,
            random_search_samples=cfg.fusion.random_search_samples,
            de_maxiter=cfg.fusion.de_maxiter,
            de_popsize=cfg.fusion.de_popsize,
            de_polish=cfg.fusion.de_polish,
            seed=cfg.experiment.seed,
            connectivity=objective_connectivity,
            local_score_normalization=model.local_score_normalization,
        )
        model.weights = result.weights
        model.alpha = result.alpha
        model.objective_score = result.objective_score
        model.objective_params = result.objective_params
        _log(f"[{ds_name}] Fusion weight optimization done in {time.perf_counter() - t0:.1f}s")
        fused = combine_global_local(
            global_sim,
            local_sims,
            weights=result.weights,
            alpha=model.alpha,
            local_score_normalization=model.local_score_normalization,
        )
        return model, fused

    if method in {"equal_average", "wildfusion_average"}:
        if method == "wildfusion_average":
            _log(
                f"[{ds_name}] fusion.method='wildfusion_average' currently resolves to the same "
                "equal-average path as 'equal_average' in this pipeline."
            )
        _log(
            f"[{ds_name}] Using equal-average fusion (alpha={model.alpha:.3f}) over {len(local_sims)} "
            f"local channels with local_score_normalization={model.local_score_normalization!r}"
        )
        fused = combine_global_local(
            global_sim,
            local_sims,
            weights={},
            alpha=model.alpha,
            local_score_normalization=model.local_score_normalization,
        )
        return model, fused

    if method == "logistic":
        _log(f"[{ds_name}] Training logistic edge fusion model")
        t0 = time.perf_counter()
        edge_model = fit_logistic_edge_model(
            global_sim01=global_sim,
            channel_matrices=local_sims,
            pairs=pairs,
            labels=labels,
            c=cfg.fusion.logistic_c,
            max_iter=cfg.fusion.logistic_max_iter,
            class_weight=resolve_logistic_class_weight(cfg.fusion.logistic_class_weight),
            add_missing_indicators=True,
        )
        _log(f"[{ds_name}] Logistic edge fusion training done in {time.perf_counter() - t0:.1f}s")
        if edge_model is None:
            _log(
                f"[{ds_name}] Logistic fusion unavailable (insufficient class diversity); "
                "falling back to equal-average fusion."
            )
            fused = combine_global_local(
                global_sim,
                local_sims,
                weights={},
                alpha=model.alpha,
                local_score_normalization=model.local_score_normalization,
            )
            return model, fused
        model.edge_model = edge_model
        model.alpha = 1.0
        fused = predict_logistic_matrix(
            edge_model,
            global_sim01=global_sim,
            channel_matrices=local_sims,
            pairs=pairs,
        )
        return model, fused

    if method == "xgboost":
        _log(f"[{ds_name}] Training XGBoost edge fusion model")
        t0 = time.perf_counter()
        edge_model = fit_xgboost_edge_model(
            global_sim01=global_sim,
            channel_matrices=local_sims,
            pairs=pairs,
            labels=labels,
            n_estimators=cfg.fusion.xgb_n_estimators,
            max_depth=cfg.fusion.xgb_max_depth,
            learning_rate=cfg.fusion.xgb_learning_rate,
            subsample=cfg.fusion.xgb_subsample,
            colsample_bytree=cfg.fusion.xgb_colsample_bytree,
            reg_lambda=cfg.fusion.xgb_reg_lambda,
            add_missing_indicators=True,
            random_state=cfg.experiment.seed,
        )
        _log(f"[{ds_name}] XGBoost edge fusion training done in {time.perf_counter() - t0:.1f}s")
        if edge_model is None:
            _log(
                f"[{ds_name}] XGBoost fusion unavailable (insufficient class diversity); "
                "falling back to equal-average fusion."
            )
            fused = combine_global_local(
                global_sim,
                local_sims,
                weights={},
                alpha=model.alpha,
                local_score_normalization=model.local_score_normalization,
            )
            return model, fused
        model.edge_model = edge_model
        model.alpha = 1.0
        fused = predict_xgboost_matrix(
            edge_model,
            global_sim01=global_sim,
            channel_matrices=local_sims,
            pairs=pairs,
        )
        return model, fused

    raise ValueError(
        f"Unsupported fusion.method='{cfg.fusion.method}'. "
        "Use one of: linear, powell_linear, equal_average, logistic, xgboost."
    )


def predict_fused_similarity(
    model: FittedFusionModel,
    *,
    ds_name: str,
    global_sim: np.ndarray,
    local_sims: dict[str, np.ndarray],
    pairs: list[tuple[int, int]],
) -> np.ndarray:
    if model.method == "logistic" and model.edge_model is not None:
        return predict_logistic_matrix(
            model.edge_model,
            global_sim01=global_sim,
            channel_matrices=local_sims,
            pairs=pairs,
        )

    if model.method == "xgboost" and model.edge_model is not None:
        return predict_xgboost_matrix(
            model.edge_model,
            global_sim01=global_sim,
            channel_matrices=local_sims,
            pairs=pairs,
        )

    if model.method in {"logistic", "xgboost"} and model.edge_model is None:
        _log(
            f"[{ds_name}] No trained {model.method} model from validation; "
            "falling back to weighted fusion on test."
        )

    weights = dict(model.weights)
    if not weights and local_sims:
        w = 1.0 / max(1, len(local_sims))
        weights = {name: w for name in sorted(local_sims)}
    return combine_global_local(
        global_sim,
        local_sims,
        weights=weights,
        alpha=float(model.alpha),
        local_score_normalization=model.local_score_normalization,
    )


__all__ = [
    "FittedFusionModel",
    "resolve_logistic_class_weight",
    "resolve_local_score_normalization",
    "fit_fusion_model",
    "predict_fused_similarity",
]
