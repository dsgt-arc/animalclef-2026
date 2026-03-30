from __future__ import annotations

"""Validation-side fit/tune stage for funnel phases A-F.

Within one dataset/fold, this stage performs:
- calibration fit
- embedding + shortlist evaluation
- local matching integration
- fusion fit
- clustering backend tuning
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calibrate.pipeline import apply_calibrator
from .cluster import default_cluster_params, normalize_clustering_method
from .config import PipelineConfig, SUPPORTED_FUSION_METHODS, normalize_fusion_method
from .eval import graph_edge_diagnostics
from .logging import log as _log
from .stages import (
    FittedClusteringModel,
    FittedFusionModel,
    apply_local_calibrators,
    fit_calibration_stage,
    fit_clustering_model,
    fit_fusion_model,
    predict_fused_similarity,
    predict_clusters,
    run_embedding,
    run_local_matching,
    run_shortlist,
    compute_validation_metrics,
)
from .dataset_split import DatasetSplitState

@dataclass
class DatasetFitState:
    cluster_model: FittedClusteringModel
    fusion_model: FittedFusionModel
    val_metrics: dict[str, object]
    local_calibrators: dict[str, object | None]
    global_calibrator: object | None
    calib_pairs_n: int
    calib_local_pairs_n: int
    b_effective: int
    val_pairs_n: int
    val_local_pairs_n: int
    val_graph_diag: dict[str, float | int | None] | None
    calib_rerank_metadata: dict[str, object] = field(default_factory=dict)
    val_rerank_metadata: dict[str, object] = field(default_factory=dict)
    refit_on_full_val: bool = False


def _cluster_params_to_str(params: dict[str, object]) -> str:
    if not params:
        return "-"
    parts = [f"{k}={v}" for k, v in sorted(params.items())]
    return ", ".join(parts)


def _slice_connectivity(connectivity, idx: np.ndarray):
    if connectivity is None:
        return None
    return connectivity[idx][:, idx]


def _slice_pairs_to_subset(
    pairs: list[tuple[int, int]],
    idx: np.ndarray,
) -> list[tuple[int, int]]:
    if not pairs:
        return []
    subset_map = {int(old_idx): int(new_idx) for new_idx, old_idx in enumerate(idx.tolist())}
    out: set[tuple[int, int]] = set()
    for i, j in pairs:
        ii = subset_map.get(int(i))
        jj = subset_map.get(int(j))
        if ii is None or jj is None or ii == jj:
            continue
        a, b = (ii, jj) if ii < jj else (jj, ii)
        out.add((a, b))
    return sorted(out)


def _resolve_nested_validation_split(
    *,
    cfg: PipelineConfig,
    val_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    n = int(len(val_df))
    all_idx = np.arange(n, dtype=np.int32)
    info: dict[str, object] = {
        "enabled": bool(cfg.data.nested_tuning),
        "applied": False,
        "fit_size": int(n),
        "eval_size": int(n),
        "fit_identities": int(val_df["identity"].nunique()) if not val_df.empty else 0,
        "eval_identities": int(val_df["identity"].nunique()) if not val_df.empty else 0,
        "inner_cv_n_splits": int(cfg.data.inner_cv_n_splits),
        "inner_cv_fold_index": int(cfg.data.inner_cv_fold_index),
        "inner_cv_seed": (
            int(cfg.data.inner_cv_seed)
            if cfg.data.inner_cv_seed is not None
            else int(cfg.experiment.seed + 17)
        ),
    }
    if not bool(cfg.data.nested_tuning):
        info["reason"] = "nested_tuning_disabled"
        return all_idx, all_idx, info

    n_splits = max(2, int(cfg.data.inner_cv_n_splits))
    n_ids = int(val_df["identity"].nunique()) if not val_df.empty else 0
    if n_ids < n_splits:
        info["reason"] = (
            f"insufficient_identities_for_inner_cv ({n_ids} < inner_cv_n_splits={n_splits})"
        )
        return all_idx, all_idx, info

    fold_index = int(cfg.data.inner_cv_fold_index) % n_splits
    seed = int(cfg.data.inner_cv_seed) if cfg.data.inner_cv_seed is not None else int(cfg.experiment.seed + 17)
    val_work = val_df.reset_index(drop=True).copy()
    val_work["_nested_row_idx"] = all_idx
    from .data import build_identity_grouped_kfold_split

    fold = build_identity_grouped_kfold_split(
        labeled_df=val_work,
        n_splits=n_splits,
        fold_index=fold_index,
        seed=seed,
        group_col="identity",
    )
    fit_idx = np.sort(fold.train_dev_df["_nested_row_idx"].to_numpy(dtype=np.int32))
    eval_idx = np.sort(fold.val_df["_nested_row_idx"].to_numpy(dtype=np.int32))
    if fit_idx.size == 0 or eval_idx.size == 0:
        info["reason"] = "empty_inner_split"
        return all_idx, all_idx, info

    info.update(
        {
            "applied": True,
            "reason": "ok",
            "fit_size": int(fit_idx.size),
            "eval_size": int(eval_idx.size),
            "fit_identities": int(fold.train_dev_identity_count),
            "eval_identities": int(fold.val_identity_count),
            "inner_cv_n_splits": int(n_splits),
            "inner_cv_fold_index": int(fold_index),
            "inner_cv_seed": int(seed),
        }
    )
    return fit_idx, eval_idx, info


def fit_dataset_model(
    *,
    cfg: PipelineConfig,
    split_state: DatasetSplitState,
    dataset_root: str,
    global_pipes,
    wt_channels,
    kornia_channels,
    calibration_method: str,
) -> DatasetFitState:
    ds_name = split_state.ds_name

    calib_result = fit_calibration_stage(
        ds_name=ds_name,
        ds_out=split_state.ds_out,
        cfg=cfg,
        calibration_method=calibration_method,
        calib_df=split_state.calib_df,
        dataset_root=dataset_root,
        global_pipes=global_pipes,
        wt_channels=wt_channels,
        kornia_channels=kornia_channels,
        pre_transform=split_state.pre_transform,
        global_row_transform=split_state.global_row_transform,
        local_row_transform=split_state.local_row_transform,
        global_view_modes=split_state.global_view_modes,
        global_view_pool=split_state.global_view_pool,
    )

    val_pairs_n = 0
    val_local_pairs_n = 0
    b_effective = int(calib_result.b_effective)
    val_graph_diag: dict[str, float | int | None] | None = None
    val_rerank_metadata: dict[str, object] = {}
    refit_on_full_val = False
    split_state.split_info["deployment_refit_on_full_val"] = False

    fusion_method = str(cfg.fusion.method).strip().lower()
    if fusion_method not in SUPPORTED_FUSION_METHODS:
        raise ValueError(
            f"Unsupported fusion.method='{cfg.fusion.method}'. "
            f"Use one of: {sorted(SUPPORTED_FUSION_METHODS)}."
        )

    cluster_model = FittedClusteringModel(
        backend=normalize_clustering_method(cfg.clustering.method),
        params=default_cluster_params(cfg.clustering),
        tuning_score=0.0,
    )
    fusion_model = FittedFusionModel(
        method=normalize_fusion_method(fusion_method),
        alpha=float(cfg.fusion.alpha_initial),
    )
    val_metrics: dict[str, object] = {}

    val_df = split_state.val_df
    if len(val_df) >= 16 and val_df["identity"].nunique() >= 4:
        _log(f"[{ds_name}] Validation stage started")
        t_stage = time.perf_counter()

        y_val = val_df["identity"].astype(str).values
        fit_idx, eval_idx, nested_info = _resolve_nested_validation_split(cfg=cfg, val_df=val_df)
        split_state.split_info["nested_tuning_info"] = nested_info
        if bool(nested_info.get("applied", False)):
            _log(
                f"[{ds_name}] Nested tuning enabled: fit={nested_info['fit_size']} "
                f"eval={nested_info['eval_size']} (inner fold "
                f"{int(nested_info['inner_cv_fold_index']) + 1}/{nested_info['inner_cv_n_splits']})"
            )
        else:
            _log(f"[{ds_name}] Nested tuning not applied: {nested_info.get('reason', 'fallback')}")

        _log(f"[{ds_name}] Computing validation global similarity")
        t0 = time.perf_counter()
        val_global_raw = run_embedding(
            cfg=cfg,
            dataset_name=ds_name,
            meta_df=val_df,
            root=dataset_root,
            pipes=global_pipes,
            view_modes=split_state.global_view_modes,
            pool_method=split_state.global_view_pool,
            row_transform=split_state.global_row_transform,
        )
        _log(f"[{ds_name}] Validation global similarity done in {time.perf_counter() - t0:.1f}s")
        val_global = apply_calibrator(val_global_raw, calib_result.global_calibrator)

        _log(f"[{ds_name}] Building validation KNN graph")
        t0 = time.perf_counter()
        val_shortlist = run_shortlist(
            val_global,
            k=cfg.retrieval.k,
            b=cfg.retrieval.b,
            mutual_knn=cfg.retrieval.mutual_knn,
            rerank_cfg=cfg.retrieval.rerank,
            with_connectivity=True,
        )
        val_pairs_n = int(len(val_shortlist.pairs))
        b_effective = int(val_shortlist.b_effective)
        val_local_pairs_n = int(len(val_shortlist.local_pairs))
        val_rerank_metadata = dict(val_shortlist.rerank_metadata)
        _log(
            f"[{ds_name}] Validation KNN graph done in {time.perf_counter() - t0:.1f}s "
            f"with {val_pairs_n} pairs"
        )
        _log(
            f"[{ds_name}] Validation local shortlist built (b={val_shortlist.b_effective}) "
            f"with {val_local_pairs_n} pairs"
        )
        np.save(split_state.ds_out / "val_knn_indices.npy", val_shortlist.knn_indices)
        np.save(split_state.ds_out / "val_knn_scores.npy", val_shortlist.knn_scores)
        val_graph_diag = graph_edge_diagnostics(
            n_nodes=len(val_df),
            pairs_before_prune=val_shortlist.pairs,
            pairs_after_prune=val_shortlist.local_pairs,
            labels=y_val,
        )

        val_local_raw = run_local_matching(
            ds_name=ds_name,
            stage="validation",
            score_mode=cfg.local.match_score_mode,
            wt_channels=wt_channels,
            kornia_channels=kornia_channels,
            meta_df=val_df,
            root=dataset_root,
            pairs=val_shortlist.local_pairs,
            pre_transform=split_state.pre_transform,
            row_transform=split_state.local_row_transform,
            gating_enabled=bool(cfg.local.gating.enabled),
            gating_low=float(cfg.local.gating.low_threshold),
            gating_high=float(cfg.local.gating.high_threshold),
            gating_sim01=val_global,
            salamander_spot_cfg=cfg.local.salamander_spot,
            runtime_device=cfg.runtime.device,
            local_resize_long_edge=cfg.local.local_resize_long_edge,
            cache_root=split_state.ds_out,
        )
        val_local = apply_local_calibrators(
            raw_mats=val_local_raw,
            calibrators=calib_result.local_calibrators,
            dataset_name=ds_name,
            stage="validation",
            allow_uncalibrated=(calibration_method == "none"),
        )

        y_fit = y_val[fit_idx]
        y_fit_int, _ = pd.factorize(y_fit)
        fit_global = val_global[np.ix_(fit_idx, fit_idx)]
        fit_local = {
            name: mat[np.ix_(fit_idx, fit_idx)]
            for name, mat in val_local.items()
        }
        fit_pairs = _slice_pairs_to_subset(val_shortlist.pairs, fit_idx)
        fit_connectivity = _slice_connectivity(val_shortlist.connectivity, fit_idx)

        selection_fusion_model, _ = fit_fusion_model(
            ds_name=ds_name,
            cfg=cfg,
            backend=cluster_model.backend,
            global_sim=fit_global,
            local_sims=fit_local,
            pairs=fit_pairs,
            labels=y_fit,
            labels_int=y_fit_int,
            connectivity=fit_connectivity,
        )

        fused_val_for_eval = predict_fused_similarity(
            selection_fusion_model,
            ds_name=ds_name,
            global_sim=val_global,
            local_sims=val_local,
            pairs=val_shortlist.pairs,
        )

        fit_sim = fused_val_for_eval[np.ix_(fit_idx, fit_idx)]

        eval_sim = fused_val_for_eval[np.ix_(eval_idx, eval_idx)]
        eval_connectivity = _slice_connectivity(val_shortlist.connectivity, eval_idx)
        y_eval = y_val[eval_idx]
        y_eval_int, _ = pd.factorize(y_eval)

        _log(f"[{ds_name}] Tuning clustering backend ({cluster_model.backend})")
        t0 = time.perf_counter()
        selection_cluster_model = fit_clustering_model(
            sim01=fit_sim,
            labels_int=y_fit_int,
            clustering_cfg=cfg.clustering,
            connectivity=fit_connectivity,
        )
        _log(
            f"[{ds_name}] Clustering tuning done in {time.perf_counter() - t0:.1f}s "
            f"with params: {_cluster_params_to_str(selection_cluster_model.params)}"
        )

        val_pred = predict_clusters(
            selection_cluster_model,
            sim01=eval_sim,
            connectivity=eval_connectivity,
        )
        val_metrics = compute_validation_metrics(
            y_true_int=y_eval_int,
            y_pred=val_pred,
            clustering_model=selection_cluster_model,
            fusion_model=selection_fusion_model,
            nested_info=nested_info,
        )
        cluster_model = selection_cluster_model
        fusion_model = selection_fusion_model
        refit_on_full_val = bool(nested_info.get("applied", False))
        if refit_on_full_val:
            _log(
                f"[{ds_name}] Nested evaluation complete; refitting deployment fusion and "
                "clustering on the full validation pool."
            )
            y_val_int, _ = pd.factorize(y_val)
            fusion_model, _ = fit_fusion_model(
                ds_name=ds_name,
                cfg=cfg,
                backend=selection_cluster_model.backend,
                global_sim=val_global,
                local_sims=val_local,
                pairs=val_shortlist.pairs,
                labels=y_val,
                labels_int=y_val_int,
                connectivity=val_shortlist.connectivity,
            )
            fused_val_for_deployment = predict_fused_similarity(
                fusion_model,
                ds_name=ds_name,
                global_sim=val_global,
                local_sims=val_local,
                pairs=val_shortlist.pairs,
            )
            cluster_model = fit_clustering_model(
                sim01=fused_val_for_deployment,
                labels_int=y_val_int,
                clustering_cfg=cfg.clustering,
                connectivity=val_shortlist.connectivity,
            )
            split_state.split_info["deployment_refit_on_full_val"] = True
            val_metrics["deployment_refit_on_full_val"] = True
            _log(
                f"[{ds_name}] Deployment refit complete; full-validation cluster params: "
                f"{_cluster_params_to_str(cluster_model.params)}"
            )
        else:
            split_state.split_info["deployment_refit_on_full_val"] = False
            val_metrics["deployment_refit_on_full_val"] = False
        _log(
            f"[{ds_name}] Validation metrics: ari_selected={float(val_metrics['ari_selected']):.4f} "
            f"backend={cluster_model.backend}"
        )
        _log(f"[{ds_name}] Validation stage complete in {time.perf_counter() - t_stage:.1f}s")
    else:
        _log("Validation tuning skipped (insufficient labeled data).")

    return DatasetFitState(
        cluster_model=cluster_model,
        fusion_model=fusion_model,
        val_metrics=val_metrics,
        local_calibrators=calib_result.local_calibrators,
        global_calibrator=calib_result.global_calibrator,
        calib_pairs_n=int(calib_result.calib_pairs_n),
        calib_local_pairs_n=int(calib_result.calib_local_pairs_n),
        b_effective=int(b_effective),
        val_pairs_n=int(val_pairs_n),
        val_local_pairs_n=int(val_local_pairs_n),
        val_graph_diag=val_graph_diag,
        calib_rerank_metadata=dict(calib_result.rerank_metadata),
        val_rerank_metadata=val_rerank_metadata,
        refit_on_full_val=bool(refit_on_full_val),
    )


__all__ = [
    "DatasetFitState",
    "SUPPORTED_FUSION_METHODS",
    "fit_dataset_model",
]
