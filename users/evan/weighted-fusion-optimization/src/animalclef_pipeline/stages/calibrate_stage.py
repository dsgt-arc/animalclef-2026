from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import pickle
import time

import numpy as np

from ..calibrate.pipeline import (
    fit_calibrator_from_pairs,
    sample_calibration_pairs,
)
from ..config import PipelineConfig
from ..logging import log as _log
from .embed_stage import run_embedding
from .local_match_stage import run_local_matching
from .shortlist_stage import run_shortlist


@dataclass
class CalibrationStageResult:
    global_calibrator: object | None = None
    local_calibrators: dict[str, object | None] = field(default_factory=dict)
    calib_pairs_n: int = 0
    calib_local_pairs_n: int = 0
    b_effective: int = 0
    rerank_metadata: dict[str, object] = field(default_factory=dict)
    ran: bool = False


def _save_calibrator(path: Path, calibrator) -> None:
    if calibrator is None:
        return
    with path.open("wb") as f:
        pickle.dump(calibrator, f)


def fit_calibration_stage(
    *,
    ds_name: str,
    ds_out: Path,
    cfg: PipelineConfig,
    calibration_method: str,
    calib_df,
    dataset_root: str,
    global_pipes,
    wt_channels,
    kornia_channels,
    pre_transform: object | None,
    global_row_transform: object | None,
    local_row_transform: object | None,
    global_view_modes: list[str],
    global_view_pool: str,
) -> CalibrationStageResult:
    result = CalibrationStageResult()
    if calibration_method == "none":
        _log("Calibration disabled (calibration.method=none).")
        return result
    if len(calib_df) < 20 or calib_df["identity"].nunique() < 4:
        _log("Calibration skipped (insufficient labeled data).")
        return result

    _log(f"[{ds_name}] Calibration stage started")
    t_stage = time.perf_counter()

    _log(f"[{ds_name}] Computing global calibration similarity")
    t0 = time.perf_counter()
    calib_sim = run_embedding(
        cfg=cfg,
        dataset_name=ds_name,
        meta_df=calib_df,
        root=dataset_root,
        pipes=global_pipes,
        view_modes=global_view_modes,
        pool_method=global_view_pool,
        row_transform=global_row_transform,
    )
    _log(f"[{ds_name}] Global calibration similarity done in {time.perf_counter() - t0:.1f}s")
    np.save(ds_out / "calib_global_sim.npy", calib_sim.astype(np.float32))

    _log(f"[{ds_name}] Building calibration KNN (k={cfg.retrieval.k}, mutual={cfg.retrieval.mutual_knn})")
    t0 = time.perf_counter()
    shortlist = run_shortlist(
        calib_sim,
        k=cfg.retrieval.k,
        b=cfg.retrieval.b,
        mutual_knn=cfg.retrieval.mutual_knn,
        rerank_cfg=cfg.retrieval.rerank,
        with_connectivity=False,
    )
    result.calib_pairs_n = int(len(shortlist.pairs))
    result.calib_local_pairs_n = int(len(shortlist.local_pairs))
    result.b_effective = int(shortlist.b_effective)
    result.rerank_metadata = dict(shortlist.rerank_metadata)
    _log(
        f"[{ds_name}] Calibration KNN built in {time.perf_counter() - t0:.1f}s "
        f"with {result.calib_pairs_n} candidate pairs"
    )
    _log(
        f"[{ds_name}] Calibration local shortlist built (b={shortlist.b_effective}) "
        f"with {result.calib_local_pairs_n} pairs"
    )
    np.save(ds_out / "calib_knn_indices.npy", shortlist.knn_indices)
    np.save(ds_out / "calib_knn_scores.npy", shortlist.knn_scores)

    calib_labels = calib_df["identity"].astype(str).values
    _log(f"[{ds_name}] Sampling calibration pairs")
    sampled_pairs = sample_calibration_pairs(
        labels=calib_labels,
        candidate_pairs=shortlist.pairs,
        positives_per_id=cfg.calibration.positive_pairs_per_id,
        hard_negative_ratio=cfg.calibration.hard_negative_ratio,
        seed=cfg.experiment.seed,
    )
    _log(f"[{ds_name}] Sampled {len(sampled_pairs)} calibration pairs")

    calib_local_pair_set = set(shortlist.local_pairs)
    calib_local_pair_set.update(sampled_pairs)
    calib_local_pairs_full = sorted(calib_local_pair_set)
    _log(
        f"[{ds_name}] Local calibration scoring {len(calib_local_pairs_full)} pairs "
        "(top-B shortlist + sampled pairs)"
    )

    _log(f"[{ds_name}] Fitting global calibrator ({calibration_method})")
    t0 = time.perf_counter()
    result.global_calibrator = fit_calibrator_from_pairs(
        method=calibration_method,
        scores_matrix=calib_sim,
        labels=calib_labels,
        pairs=sampled_pairs,
        min_pairs=cfg.calibration.min_pairs_per_channel,
    )
    _log(f"[{ds_name}] Global calibrator fit in {time.perf_counter() - t0:.1f}s")
    _save_calibrator(ds_out / "calib_global.pkl", result.global_calibrator)

    local_calib_raw = run_local_matching(
        ds_name=ds_name,
        stage="calibration",
        score_mode=cfg.local.match_score_mode,
        wt_channels=wt_channels,
        kornia_channels=kornia_channels,
        meta_df=calib_df,
        root=dataset_root,
        pairs=calib_local_pairs_full,
        pre_transform=pre_transform,
        row_transform=local_row_transform,
        gating_enabled=bool(cfg.local.gating.enabled),
        gating_low=float(cfg.local.gating.low_threshold),
        gating_high=float(cfg.local.gating.high_threshold),
        gating_sim01=calib_sim,
        salamander_spot_cfg=cfg.local.salamander_spot,
        runtime_device=cfg.runtime.device,
        local_resize_long_edge=cfg.local.local_resize_long_edge,
        cache_root=ds_out,
    )

    for name, raw_mat in local_calib_raw.items():
        _log(f"[{ds_name}] Fitting local calibrator: {name}")
        t0 = time.perf_counter()
        cal = fit_calibrator_from_pairs(
            method=calibration_method,
            scores_matrix=raw_mat,
            labels=calib_labels,
            pairs=sampled_pairs,
            min_pairs=cfg.calibration.min_pairs_per_channel,
        )
        result.local_calibrators[name] = cal
        _save_calibrator(ds_out / f"calib_{name}.pkl", cal)
        _log(f"[{ds_name}] Local calibrator {name} fit in {time.perf_counter() - t0:.1f}s")

    _log(f"[{ds_name}] Calibration stage complete in {time.perf_counter() - t_stage:.1f}s")
    result.ran = True
    return result


__all__ = ["CalibrationStageResult", "fit_calibration_stage"]
