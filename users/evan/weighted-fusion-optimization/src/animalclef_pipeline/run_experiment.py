from __future__ import annotations

from pathlib import Path

from .calibrate.pipeline import normalize_calibration_method
from .config import PipelineConfig
from .data import list_dataset_bundles, load_competition_metadata
from .embed.pipeline import build_global_pipelines
from .logging import log as _log
from .match.kornia_backend import build_kornia_channels
from .match.wildlife_backend import build_wildlife_tools_channels
from .run_dataset import run_dataset_bundle
from .runners.experiment_log import ExperimentRecord, append_experiment_record
from .submission import write_submission
from .utils import ensure_dir, set_seed, write_json


def _use_identity_grouped_cv(cfg: PipelineConfig) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    if strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}:
        return True
    if strategy in {"single_holdout", "holdout", "single"}:
        return False
    raise ValueError(
        f"Unsupported data.split_strategy='{cfg.data.split_strategy}'. "
        "Use 'identity_group_kfold' or 'single_holdout'."
    )


def run_pipeline(cfg: PipelineConfig, *, config_path: str | None = None) -> Path:
    cfg.validate()
    set_seed(cfg.experiment.seed)
    out_root = ensure_dir(cfg.logging.save_dir)
    _log(f"Experiment: {cfg.experiment.name}")
    if cfg.logging.wandb_project:
        _log(
            f"W&B logging requested (project='{cfg.logging.wandb_project}'), "
            "but direct wandb integration is not enabled in this pipeline entrypoint."
        )

    calibration_method = normalize_calibration_method(cfg.calibration.method)

    _log("Loading AnimalCLEF2026 metadata...")
    dataset, meta, sample = load_competition_metadata(cfg.data.root_dir)
    bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
    if not bundles:
        raise RuntimeError("No datasets selected. Check config.data.datasets")
    all_datasets = set(meta["dataset"].astype(str).unique().tolist())
    selected_datasets = {bundle.name for bundle in bundles}
    partial_submission = selected_datasets != all_datasets

    _log("Building global pipelines...")
    global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
    if bool(cfg.local.skip_matching):
        _log("Local matching disabled via local.skip_matching=true (embedding-only fast path).")
        wt_channels = {}
        kornia_channels = {}
    else:
        _log("Building wildlife-tools local channels...")
        wt_channels = build_wildlife_tools_channels(cfg.local, device=cfg.runtime.device)
        _log("Building Kornia local channels...")
        kornia_channels = build_kornia_channels(cfg.local, device=cfg.runtime.device)
    _log(
        f"Channel inventory: global={len(global_pipes)} wildlife_tools={len(wt_channels)} kornia={len(kornia_channels)}"
    )
    use_identity_cv = _use_identity_grouped_cv(cfg)

    pred_frames = []
    summary: dict[str, dict[str, object]] = {}
    for bundle in bundles:
        result = run_dataset_bundle(
            cfg=cfg,
            bundle=bundle,
            dataset_root=dataset.root,
            out_root=out_root,
            global_pipes=global_pipes,
            wt_channels=wt_channels,
            kornia_channels=kornia_channels,
            calibration_method=calibration_method,
            use_identity_cv=use_identity_cv,
        )
        pred_frames.append(result.prediction_frame)
        summary[result.dataset_name] = result.diagnostics

    write_json(out_root / "summary.json", summary)
    missing_cluster_label = "cluster_error_0" if partial_submission else None
    if partial_submission:
        _log(
            "Partial-dataset run detected; filling missing submission rows with "
            "cluster_error_0 (not suitable for final submissions)."
        )
    submission_path = write_submission(
        sample,
        pred_frames,
        out_root / "submission.csv",
        missing_cluster_label=missing_cluster_label,
    )

    record = ExperimentRecord.from_run(
        experiment_name=str(cfg.experiment.name),
        output_dir=str(out_root),
        submission_path=str(submission_path),
        config_path=config_path,
        datasets=sorted(summary.keys()),
        summary=summary,
    )
    registry_path = append_experiment_record(out_root.parent / "experiment_registry.jsonl", record)
    _log(f"Experiment registry updated: {registry_path}")
    _log(f"Done. Wrote submission: {submission_path}")
    return submission_path


__all__ = ["run_pipeline"]
