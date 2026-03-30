from __future__ import annotations

"""Dataset preparation stage (protocol + split scaffolding).

This module maps to the experiment harness requirements before funnel phases A-F:
- species isolation
- grouped CV / nested split inputs
- preprocessing view resolution
- calibration/validation subset construction
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DatasetSamplingCaps, PipelineConfig
from .data import (
    DatasetBundle,
    build_identity_grouped_kfold_split,
    make_calibration_subset,
    make_validation_subset,
)
from .logging import log as _log
from .preprocess import (
    build_dataset_pre_transform,
    build_orientation_row_transform,
    resolve_preprocess_mode,
)
from .utils import ensure_dir
from .stages import resolve_global_view_modes, resolve_multiview_pool


@dataclass
class DatasetSplitState:
    ds_name: str
    ds_out: Path
    preprocess_mode: str
    pre_transform: object | None
    global_row_transform: object | None
    local_row_transform: object | None
    global_view_modes: list[str]
    global_view_pool: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    calib_df: pd.DataFrame
    val_df: pd.DataFrame
    caps: DatasetSamplingCaps
    split_info: dict[str, object]


def _dataset_caps(cfg: PipelineConfig, dataset_name: str) -> DatasetSamplingCaps:
    return cfg.data.caps_for_dataset(dataset_name)


def _assert_single_species_run(ds_name: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    if "species" not in train_df.columns:
        raise AssertionError(
            f"Expected 'species' column in train metadata for dataset '{ds_name}'. "
            "Cannot enforce species-separated clustering without it."
        )
    if "species" not in test_df.columns:
        raise AssertionError(
            f"Expected 'species' column in test metadata for dataset '{ds_name}'. "
            "Cannot enforce species-separated clustering without it."
        )

    train_species = set(train_df["species"].dropna().astype(str).unique().tolist())
    test_species = set(test_df["species"].dropna().astype(str).unique().tolist())
    all_species = sorted(train_species | test_species)
    if len(all_species) != 1:
        raise AssertionError(
            "Mixed species in single clustering run "
            f"(dataset={ds_name}, train_species={sorted(train_species)}, "
            f"test_species={sorted(test_species)})"
        )


def prepare_dataset_split(
    *,
    cfg: PipelineConfig,
    bundle: DatasetBundle,
    out_root: Path,
    use_identity_cv: bool,
) -> DatasetSplitState:
    ds_name = bundle.name
    ds_out = ensure_dir(out_root / ds_name)
    _log(f"=== Dataset: {ds_name} ===")

    preprocess_mode = resolve_preprocess_mode(cfg.preprocessing, ds_name)
    pre_transform = build_dataset_pre_transform(
        cfg.preprocessing,
        ds_name,
        runtime_device=cfg.runtime.device,
    )
    global_row_transform = build_orientation_row_transform(
        cfg.preprocessing,
        ds_name,
        apply_to="global",
    )
    local_row_transform = build_orientation_row_transform(
        cfg.preprocessing,
        ds_name,
        apply_to="local",
    )
    _log(f"[{ds_name}] preprocessing.mode={preprocess_mode}")
    if global_row_transform is not None or local_row_transform is not None:
        _log(
            f"[{ds_name}] orientation canonicalization active: "
            f"global={global_row_transform is not None} "
            f"local={local_row_transform is not None}"
        )
    global_view_modes = resolve_global_view_modes(cfg, ds_name)
    global_view_pool = resolve_multiview_pool(cfg.preprocessing.multiview_pool)
    if len(global_view_modes) > 1:
        _log(
            f"[{ds_name}] global multi-view pooling enabled: modes={global_view_modes} "
            f"pool={global_view_pool}"
        )

    train_df = bundle.train_df
    test_df = bundle.test_df
    _assert_single_species_run(ds_name, train_df, test_df)
    labeled_train = train_df.dropna(subset=["identity"]).copy()
    caps = _dataset_caps(cfg, ds_name)
    split_info: dict[str, object] = {
        "strategy": str(cfg.data.split_strategy),
        "cv_n_splits": int(cfg.data.cv_n_splits),
        "cv_fold_index": int(cfg.data.cv_fold_index),
        "train_dev_identities": int(labeled_train["identity"].nunique()) if not labeled_train.empty else 0,
        "val_identities": 0,
        "nested_tuning": bool(cfg.data.nested_tuning),
        "inner_cv_n_splits": int(cfg.data.inner_cv_n_splits),
        "inner_cv_fold_index": int(cfg.data.inner_cv_fold_index),
        "inner_cv_seed": (
            int(cfg.data.inner_cv_seed)
            if cfg.data.inner_cv_seed is not None
            else int(cfg.experiment.seed + 17)
        ),
    }

    train_dev_df = labeled_train
    val_pool_df = labeled_train
    if labeled_train.empty:
        _log(f"[{ds_name}] no labeled train rows; skipping identity split")
    elif use_identity_cv:
        cv_seed = int(cfg.data.cv_seed) if cfg.data.cv_seed is not None else int(cfg.experiment.seed)
        fold = build_identity_grouped_kfold_split(
            labeled_df=labeled_train,
            n_splits=int(cfg.data.cv_n_splits),
            fold_index=int(cfg.data.cv_fold_index),
            seed=cv_seed,
            group_col="identity",
        )
        train_dev_df = fold.train_dev_df
        val_pool_df = fold.val_df
        split_info["train_dev_identities"] = int(fold.train_dev_identity_count)
        split_info["val_identities"] = int(fold.val_identity_count)
        split_info["cv_seed"] = cv_seed
        _log(
            f"[{ds_name}] identity-grouped CV fold "
            f"{int(cfg.data.cv_fold_index) + 1}/{int(cfg.data.cv_n_splits)}: "
            f"train/dev IDs={fold.train_dev_identity_count} val IDs={fold.val_identity_count}"
        )
    else:
        _log(f"[{ds_name}] using single holdout split")

    calib_df = make_calibration_subset(
        train_dev_df,
        max_per_id=caps.calib_max_per_id,
        max_total=caps.calib_max_total,
        seed=cfg.experiment.seed,
    )
    if use_identity_cv:
        val_df = make_validation_subset(
            val_pool_df,
            excluded_image_ids=set(),
            max_per_id=max(1, int(caps.val_max_per_id)),
            max_total=int(caps.val_max_total),
            seed=cfg.experiment.seed + 7,
            min_images_per_identity=2,
        )
    else:
        val_df = make_validation_subset(
            labeled_train,
            excluded_image_ids=set(calib_df["image_id"].tolist()),
            max_per_id=caps.val_max_per_id,
            max_total=caps.val_max_total,
            seed=cfg.experiment.seed + 7,
        )
    split_info["n_train_dev_rows"] = int(len(train_dev_df))
    split_info["n_val_pool_rows"] = int(len(val_pool_df))
    split_info["n_val_rows"] = int(len(val_df))
    split_info["val_identities_after_caps"] = int(val_df["identity"].nunique()) if not val_df.empty else 0

    _log(f"train={len(train_df)} test={len(test_df)} calib={len(calib_df)} val={len(val_df)}")
    _log(
        "caps="
        f"(calib_max_per_id={caps.calib_max_per_id}, "
        f"calib_max_total={caps.calib_max_total}, "
        f"val_max_per_id={caps.val_max_per_id}, "
        f"val_max_total={caps.val_max_total})"
    )
    return DatasetSplitState(
        ds_name=ds_name,
        ds_out=ds_out,
        preprocess_mode=preprocess_mode,
        pre_transform=pre_transform,
        global_row_transform=global_row_transform,
        local_row_transform=local_row_transform,
        global_view_modes=global_view_modes,
        global_view_pool=global_view_pool,
        train_df=train_df,
        test_df=test_df,
        calib_df=calib_df,
        val_df=val_df,
        caps=caps,
        split_info=split_info,
    )


__all__ = [
    "DatasetSplitState",
    "prepare_dataset_split",
]
