from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..calibrate.pipeline import apply_calibrator
from ..config import SalamanderSpotConfig
from ..match.kornia_backend import compute_kornia_matrices
from ..match.spot_geometry_backend import compute_spot_geometry_matrices
from ..match.wildlife_backend import compute_wildlife_tools_matrices
from ..logging import log as _log
from ..match import gate_pairs
from ..preprocess.salamander_spots import build_or_load_spot_artifacts, resolve_local_mask_artifacts


def _spot_active_for_dataset(ds_name: str, cfg: SalamanderSpotConfig | None) -> bool:
    if cfg is None or not bool(cfg.enabled):
        return False
    ds = str(ds_name).strip().lower()
    allowed = {str(x).strip().lower() for x in cfg.datasets}
    return ds in allowed


def run_local_matching(
    *,
    ds_name: str,
    stage: str,
    score_mode: str = "matches",
    wt_channels,
    kornia_channels,
    meta_df,
    root: str,
    pairs: list[tuple[int, int]],
    pre_transform: object | None,
    row_transform: object | None = None,
    gating_enabled: bool = False,
    gating_low: float = 0.15,
    gating_high: float = 0.85,
    gating_sim01: np.ndarray | None = None,
    salamander_spot_cfg: SalamanderSpotConfig | None = None,
    runtime_device: str = "cpu",
    local_resize_long_edge: int = 512,
    cache_root: str | Path | None = None,
) -> dict[str, np.ndarray]:
    spot_cfg = salamander_spot_cfg
    spot_active = _spot_active_for_dataset(ds_name, spot_cfg)
    spot_geometry_only = bool(
        spot_active and spot_cfg is not None and bool(spot_cfg.run_spot_geometry)
    )
    if not wt_channels and not kornia_channels and not spot_geometry_only:
        _log(f"[{ds_name}] Skipping local {stage} channels (no local channels configured).")
        return {}

    effective_pairs = pairs
    if gating_enabled:
        if gating_sim01 is None:
            _log(
                f"[{ds_name}] Gating enabled for local {stage} channels, "
                "but no similarity matrix provided; skipping gating."
            )
        else:
            effective_pairs = gate_pairs(
                pairs=pairs,
                sim01=gating_sim01,
                low_threshold=float(gating_low),
                high_threshold=float(gating_high),
            )
            _log(
                f"[{ds_name}] Local {stage} gating kept {len(effective_pairs)}/{len(pairs)} pairs "
                f"(window=[{float(gating_low):.3f}, {float(gating_high):.3f}])."
            )
    if not effective_pairs:
        _log(f"[{ds_name}] No pairs to score for local {stage} channels after gating; skipping local matching.")
        return {}

    spot_artifacts = None
    spot_cache_root = Path(cache_root) if cache_root is not None else Path.cwd()
    if spot_active and spot_cfg is not None:
        needs_spots = bool(
            spot_cfg.run_spot_geometry
            or spot_cfg.run_spot_masked_wildlife
            or spot_cfg.run_spot_masked_kornia
        )
        if needs_spots:
            _log(f"[{ds_name}] Building/loading salamander spot artifacts for local {stage} channels")
            t0 = time.perf_counter()
            spot_artifacts = build_or_load_spot_artifacts(
                meta_df,
                root=root,
                cfg=spot_cfg,
                local_long_edge=int(local_resize_long_edge),
                runtime_device=str(runtime_device),
                cache_root=spot_cache_root,
            )
            _log(
                f"[{ds_name}] Spot artifacts ready for local {stage} channels in "
                f"{time.perf_counter() - t0:.1f}s"
            )

    mask_mode = str(getattr(spot_cfg, "local_mask_mode", "spot")).strip().lower()
    mask_fullres = None
    mask_square = None
    mask_suffix = "spot"
    if spot_artifacts is not None and spot_cfg is not None:
        mask_fullres, mask_square = resolve_local_mask_artifacts(
            spot_artifacts,
            mask_mode=mask_mode,
        )
        mask_suffix = mask_mode
        _log(f"[{ds_name}] Applying salamander local mask mode='{mask_mode}' for {stage} channels.")

    wt_effective = dict(wt_channels)
    wt_spot_names: set[str] = set()
    if spot_artifacts is not None and spot_cfg is not None and bool(spot_cfg.run_spot_masked_wildlife):
        wt_effective = {}
        for name, channel in wt_channels.items():
            # LOFTR path is grayscale + no keypoint descriptor tensors to mask-filter.
            if "loftr" in str(name).lower():
                wt_effective[name] = channel
                continue
            sname = f"{name}_{mask_suffix}"
            wt_effective[sname] = channel
            wt_spot_names.add(sname)

    k_effective = dict(kornia_channels)
    k_spot_names: set[str] = set()
    if spot_artifacts is not None and spot_cfg is not None and bool(spot_cfg.run_spot_masked_kornia):
        k_effective = {}
        for name, channel in kornia_channels.items():
            sname = f"{name}_{mask_suffix}"
            k_effective[sname] = channel
            k_spot_names.add(sname)

    _log(f"[{ds_name}] Running wildlife-tools local {stage} channels")
    t0 = time.perf_counter()
    wt_raw = compute_wildlife_tools_matrices(
        wt_effective,
        meta_df=meta_df,
        root=root,
        pairs=effective_pairs,
        pre_transform=pre_transform,
        row_transform=row_transform,
        score_mode=score_mode,
        spot_local_masks_fullres=mask_fullres,
        spot_local_masks_square=mask_square,
        spot_channel_names=wt_spot_names,
    )
    _log(f"[{ds_name}] wildlife-tools local {stage} channels done in {time.perf_counter() - t0:.1f}s")

    _log(f"[{ds_name}] Running Kornia local {stage} channels")
    t0 = time.perf_counter()
    k_raw = compute_kornia_matrices(
        k_effective,
        meta_df=meta_df,
        root=root,
        pairs=effective_pairs,
        pre_transform=pre_transform,
        row_transform=row_transform,
        spot_masks_fullres=mask_fullres,
        spot_channel_names=k_spot_names,
    )
    _log(f"[{ds_name}] Kornia local {stage} channels done in {time.perf_counter() - t0:.1f}s")

    geom_raw: dict[str, np.ndarray] = {}
    if spot_artifacts is not None and spot_cfg is not None and bool(spot_cfg.run_spot_geometry):
        _log(f"[{ds_name}] Running spot geometry local {stage} channels")
        t0 = time.perf_counter()
        geom_raw = compute_spot_geometry_matrices(
            artifacts=spot_artifacts,
            pairs=effective_pairs,
            channels=[str(x) for x in spot_cfg.geometry_channels],
        )
        _log(f"[{ds_name}] Spot geometry local {stage} channels done in {time.perf_counter() - t0:.1f}s")
    return {**wt_raw, **k_raw, **geom_raw}


def apply_local_calibrators(
    raw_mats: dict[str, np.ndarray],
    calibrators: dict[str, object | None],
    *,
    dataset_name: str,
    stage: str,
    allow_uncalibrated: bool = False,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, raw in raw_mats.items():
        calibrator = calibrators.get(name)
        if calibrator is None:
            if allow_uncalibrated:
                out[name] = np.asarray(raw, dtype=np.float32).copy()
                _log(
                    f"[{dataset_name}] Using raw uncalibrated local channel '{name}' at {stage} "
                    "(calibration disabled)."
                )
                continue
            _log(
                f"[{dataset_name}] Skipping local channel '{name}' at {stage}: "
                "calibrator unavailable (insufficient calibration pairs)."
            )
            continue
        out[name] = apply_calibrator(raw, calibrator)
    return out


__all__ = ["run_local_matching", "apply_local_calibrators"]
