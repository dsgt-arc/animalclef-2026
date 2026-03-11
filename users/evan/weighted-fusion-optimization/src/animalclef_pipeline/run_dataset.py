from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import PipelineConfig
from .data import DatasetBundle
from .dataset_fit import fit_dataset_model
from .dataset_predict import predict_dataset_output
from .dataset_split import prepare_dataset_split


@dataclass
class DatasetRunResult:
    dataset_name: str
    prediction_frame: pd.DataFrame
    diagnostics: dict[str, object]


def run_dataset_bundle(
    *,
    cfg: PipelineConfig,
    bundle: DatasetBundle,
    dataset_root: str,
    out_root: Path,
    global_pipes,
    wt_channels,
    kornia_channels,
    calibration_method: str,
    use_identity_cv: bool,
) -> DatasetRunResult:
    split_state = prepare_dataset_split(
        cfg=cfg,
        bundle=bundle,
        out_root=out_root,
        use_identity_cv=use_identity_cv,
    )
    fit_state = fit_dataset_model(
        cfg=cfg,
        split_state=split_state,
        dataset_root=dataset_root,
        global_pipes=global_pipes,
        wt_channels=wt_channels,
        kornia_channels=kornia_channels,
        calibration_method=calibration_method,
    )
    pred_frame, diag = predict_dataset_output(
        cfg=cfg,
        split_state=split_state,
        fit_state=fit_state,
        dataset_root=dataset_root,
        global_pipes=global_pipes,
        wt_channels=wt_channels,
        kornia_channels=kornia_channels,
        calibration_method=calibration_method,
    )
    return DatasetRunResult(
        dataset_name=split_state.ds_name,
        prediction_frame=pred_frame,
        diagnostics=diag,
    )


__all__ = [
    "DatasetRunResult",
    "run_dataset_bundle",
]
