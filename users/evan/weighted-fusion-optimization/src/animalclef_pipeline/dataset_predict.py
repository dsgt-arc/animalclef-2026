from __future__ import annotations

"""Test-time prediction stage using locked fit decisions.

This mirrors the tuned validation path and emits:
- test clusters
- graph diagnostics
- dataset diagnostics.json payload
"""

import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from .calibrate.pipeline import apply_calibrator
from .config import PipelineConfig
from .eval import graph_edge_diagnostics
from .graph import graph_stats
from .logging import log as _log
from .preprocess import (
    describe_orientation_canonicalization,
    resolve_segmentation_backend_for_mode,
)
from .preprocess.segment import (
    DEFAULT_SAM3_MODEL_ID,
    SAM3_CLEANUP_BLUR_SIGMA,
    SAM3_CLEANUP_CLOSE_KERNEL,
    SAM3_CLEANUP_OPEN_KERNEL,
    SAM3_INSTANCE_THRESHOLD,
    SAM3_MASK_THRESHOLD,
    resolve_sam3_prompt_profile_name,
    resolve_sam3_prompts,
)
from .stages import (
    apply_local_calibrators,
    predict_clusters,
    predict_fused_similarity,
    run_embedding,
    run_local_matching,
    run_shortlist,
)
from .submission import build_prediction_frame
from .utils import write_json
from .dataset_fit import DatasetFitState
from .dataset_split import DatasetSplitState


def _rerank_payload(cfg, stage_metadata: dict[str, object]) -> dict[str, object]:
    return {
        "configured": asdict(cfg.retrieval.rerank),
        "stage": dict(stage_metadata),
    }


def predict_dataset_output(
    *,
    cfg: PipelineConfig,
    split_state: DatasetSplitState,
    fit_state: DatasetFitState,
    dataset_root: str,
    global_pipes,
    wt_channels,
    kornia_channels,
    calibration_method: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    ds_name = split_state.ds_name
    test_df = split_state.test_df
    spot_cfg = cfg.local.salamander_spot
    spot_dataset_set = {str(x).strip().lower() for x in spot_cfg.datasets}
    spot_applied = bool(spot_cfg.enabled) and str(ds_name).strip().lower() in spot_dataset_set
    resolved_seg_backend = resolve_segmentation_backend_for_mode(
        cfg.preprocessing,
        split_state.preprocess_mode,
    )
    sam3_active = resolved_seg_backend == "sam3"
    sam3_positive_prompts: list[str] = []
    sam3_negative_prompts: list[str] = []
    sam3_profile_name: str | None = None
    if sam3_active:
        sam3_positive_prompts, sam3_negative_prompts = resolve_sam3_prompts(ds_name)
        sam3_profile_name = resolve_sam3_prompt_profile_name(ds_name)

    _log(f"[{ds_name}] Test stage started")
    t_stage = time.perf_counter()

    _log(f"[{ds_name}] Computing test global similarity")
    t0 = time.perf_counter()
    test_global_raw = run_embedding(
        cfg=cfg,
        dataset_name=ds_name,
        meta_df=test_df,
        root=dataset_root,
        pipes=global_pipes,
        view_modes=split_state.global_view_modes,
        pool_method=split_state.global_view_pool,
        row_transform=split_state.global_row_transform,
    )
    _log(f"[{ds_name}] Test global similarity done in {time.perf_counter() - t0:.1f}s")
    test_global = apply_calibrator(test_global_raw, fit_state.global_calibrator)

    _log(f"[{ds_name}] Building test KNN graph")
    t0 = time.perf_counter()
    test_shortlist = run_shortlist(
        test_global,
        k=cfg.retrieval.k,
        b=cfg.retrieval.b,
        mutual_knn=cfg.retrieval.mutual_knn,
        rerank_cfg=cfg.retrieval.rerank,
        with_connectivity=True,
    )
    test_pairs_n = int(len(test_shortlist.pairs))
    b_effective = int(test_shortlist.b_effective)
    test_local_pairs_n = int(len(test_shortlist.local_pairs))
    _log(
        f"[{ds_name}] Test KNN graph done in {time.perf_counter() - t0:.1f}s "
        f"with {test_pairs_n} pairs"
    )
    _log(
        f"[{ds_name}] Test local shortlist built (b={test_shortlist.b_effective}) "
        f"with {test_local_pairs_n} pairs"
    )
    np.save(split_state.ds_out / "test_knn_indices.npy", test_shortlist.knn_indices)
    np.save(split_state.ds_out / "test_knn_scores.npy", test_shortlist.knn_scores)
    test_graph_diag = graph_edge_diagnostics(
        n_nodes=len(test_df),
        pairs_before_prune=test_shortlist.pairs,
        pairs_after_prune=test_shortlist.local_pairs,
        labels=None,
    )

    test_local_raw = run_local_matching(
        ds_name=ds_name,
        stage="test",
        score_mode=cfg.local.match_score_mode,
        wt_channels=wt_channels,
        kornia_channels=kornia_channels,
        meta_df=test_df,
        root=dataset_root,
        pairs=test_shortlist.local_pairs,
        pre_transform=split_state.pre_transform,
        row_transform=split_state.local_row_transform,
        gating_enabled=bool(cfg.local.gating.enabled),
        gating_low=float(cfg.local.gating.low_threshold),
        gating_high=float(cfg.local.gating.high_threshold),
        gating_sim01=test_global,
        salamander_spot_cfg=cfg.local.salamander_spot,
        runtime_device=cfg.runtime.device,
        local_resize_long_edge=cfg.local.local_resize_long_edge,
        cache_root=split_state.ds_out,
    )
    test_local = apply_local_calibrators(
        raw_mats=test_local_raw,
        calibrators=fit_state.local_calibrators,
        dataset_name=ds_name,
        stage="test",
        allow_uncalibrated=(calibration_method == "none"),
    )

    fused_test = predict_fused_similarity(
        fit_state.fusion_model,
        ds_name=ds_name,
        global_sim=test_global,
        local_sims=test_local,
        pairs=test_shortlist.pairs,
    )
    pred = predict_clusters(
        fit_state.cluster_model,
        sim01=fused_test,
        connectivity=test_shortlist.connectivity,
    )

    pred_frame = build_prediction_frame(test_df, pred, ds_name)
    pred_frame.to_csv(split_state.ds_out / "clusters.csv", index=False)

    diag = {
        "dataset": ds_name,
        "experiment_name": str(cfg.experiment.name),
        "n_train": int(len(split_state.train_df)),
        "n_test": int(len(test_df)),
        "n_calib": int(len(split_state.calib_df)),
        "n_val": int(len(split_state.val_df)),
        "n_channels_wt": int(len(wt_channels)),
        "n_channels_kornia": int(len(kornia_channels)),
        "retrieval": {
            "k": int(cfg.retrieval.k),
            "b_local": int(b_effective),
            "mutual_knn": bool(cfg.retrieval.mutual_knn),
            "rerank": {
                "calibration": _rerank_payload(cfg, fit_state.calib_rerank_metadata),
                "validation": _rerank_payload(cfg, fit_state.val_rerank_metadata),
                "test": _rerank_payload(cfg, test_shortlist.rerank_metadata),
            },
        },
        "local": {
            "skip_matching": bool(cfg.local.skip_matching),
            "match_score_mode": str(cfg.local.match_score_mode),
            "gating": {
                "enabled": bool(cfg.local.gating.enabled),
                "low_threshold": float(cfg.local.gating.low_threshold),
                "high_threshold": float(cfg.local.gating.high_threshold),
            },
            "salamander_spot": {
                "enabled": bool(spot_cfg.enabled),
                "applied": bool(spot_applied),
                "datasets": [str(x) for x in spot_cfg.datasets],
                "local_mask_mode": (str(spot_cfg.local_mask_mode) if spot_applied else "raw"),
                "run_spot_geometry": bool(spot_cfg.run_spot_geometry),
                "run_spot_masked_wildlife": bool(spot_cfg.run_spot_masked_wildlife),
                "run_spot_masked_kornia": bool(spot_cfg.run_spot_masked_kornia),
                "geometry_channels": [str(x) for x in spot_cfg.geometry_channels],
                "cache_enabled": bool(spot_cfg.cache_enabled),
                "cache_subdir": str(spot_cfg.cache_subdir),
            },
        },
        "preprocessing": {
            "mode": split_state.preprocess_mode,
            "global_view_modes": list(split_state.global_view_modes),
            "global_view_pool": split_state.global_view_pool,
            "seg_backend": resolved_seg_backend,
            "seg_backend_configured": str(cfg.preprocessing.seg_backend),
            "black_threshold": int(cfg.preprocessing.black_threshold),
            "black_padding": int(cfg.preprocessing.black_padding),
            "seg_imgsz": int(cfg.preprocessing.seg_imgsz),
            "seg_conf": float(cfg.preprocessing.seg_conf),
            "seg_iou": float(cfg.preprocessing.seg_iou),
            "seg_min_mask_area_ratio": float(cfg.preprocessing.seg_min_mask_area_ratio),
            "orientation_canonicalization": describe_orientation_canonicalization(
                cfg.preprocessing,
                ds_name,
            ),
            "sam3_model_id": (
                DEFAULT_SAM3_MODEL_ID
                if sam3_active
                else None
            ),
            "sam3_positive_prompts": (
                list(sam3_positive_prompts)
                if sam3_active
                else []
            ),
            "sam3_negative_prompts": (
                list(sam3_negative_prompts)
                if sam3_active
                else []
            ),
            "sam3_profile": (
                sam3_profile_name
                if sam3_active
                else None
            ),
            "sam3_instance_threshold": (
                float(SAM3_INSTANCE_THRESHOLD)
                if sam3_active
                else None
            ),
            "sam3_mask_threshold": (
                float(SAM3_MASK_THRESHOLD)
                if sam3_active
                else None
            ),
            "sam3_cleanup_open_kernel": (
                int(SAM3_CLEANUP_OPEN_KERNEL)
                if sam3_active
                else None
            ),
            "sam3_cleanup_close_kernel": (
                int(SAM3_CLEANUP_CLOSE_KERNEL)
                if sam3_active
                else None
            ),
            "sam3_cleanup_blur_sigma": (
                float(SAM3_CLEANUP_BLUR_SIGMA)
                if sam3_active
                else None
            ),
        },
        "pair_counts": {
            "calib_knn_pairs": int(fit_state.calib_pairs_n),
            "calib_local_pairs": int(fit_state.calib_local_pairs_n),
            "val_knn_pairs": int(fit_state.val_pairs_n),
            "val_local_pairs": int(fit_state.val_local_pairs_n),
            "test_knn_pairs": int(test_pairs_n),
            "test_local_pairs": int(test_local_pairs_n),
        },
        "dataset_caps": {
            "calib_max_per_id": int(split_state.caps.calib_max_per_id),
            "calib_max_total": int(split_state.caps.calib_max_total),
            "val_max_per_id": int(split_state.caps.val_max_per_id),
            "val_max_total": int(split_state.caps.val_max_total),
        },
        "split": split_state.split_info,
        "calibration_method": calibration_method,
        "backend": fit_state.cluster_model.backend,
        "cluster_params": {
            key: (
                float(value)
                if isinstance(value, np.floating)
                else int(value)
                if isinstance(value, np.integer)
                else bool(value)
                if isinstance(value, np.bool_)
                else value
            )
            for key, value in sorted(fit_state.cluster_model.params.items())
        },
        "fusion_method": str(cfg.fusion.method),
        "fusion_method_resolved": fit_state.fusion_model.method,
        "fusion_optimizer": fit_state.fusion_model.optimizer,
        "deployment": {
            "refit_on_full_val": bool(fit_state.refit_on_full_val),
        },
        "wandb_project": str(cfg.logging.wandb_project) if cfg.logging.wandb_project else None,
        "alpha": float(fit_state.fusion_model.alpha),
        "agglo_threshold": (
            float(fit_state.cluster_model.params.get("threshold", 0.0))
            if fit_state.cluster_model.backend == "agglo"
            else None
        ),
        "weights": {k: float(v) for k, v in sorted(fit_state.fusion_model.weights.items())},
        "graph": graph_stats(len(test_df), test_shortlist.pairs),
        "graph_diagnostics": {
            "val": fit_state.val_graph_diag,
            "test": test_graph_diag,
        },
        "val": fit_state.val_metrics,
    }
    write_json(split_state.ds_out / "diagnostics.json", diag)
    _log(
        f"[{ds_name}] Test stage complete in {time.perf_counter() - t_stage:.1f}s; "
        f"backend={fit_state.cluster_model.backend}, clusters={pred_frame['cluster'].nunique()}"
    )
    return pred_frame, diag


__all__ = ["predict_dataset_output"]
