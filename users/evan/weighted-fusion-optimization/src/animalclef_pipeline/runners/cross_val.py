"""Cross-validation runner: iterate folds, collect metrics, compute aggregates.

Usage (CLI)::

    python -m animalclef_pipeline.cross_val --config experiments/000-template/config.yaml

Or programmatically::

    from animalclef_pipeline.runners import run_cross_validation
    summary = run_cross_validation(cfg)
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PipelineConfig, load_config
from ..main import run_pipeline
from ..utils import ensure_dir, write_json


# ── Metric keys we track across folds ──────────────────────────────────────
_VAL_METRIC_KEYS = [
    "ari_selected",
    "ari_agglo",
    "pairwise_precision",
    "pairwise_recall",
    "pairwise_f1",
    "bcubed_precision",
    "bcubed_recall",
    "bcubed_f1",
    "pred_n_clusters",
    "pred_n_singleton_clusters",
    "pred_singleton_rate",
    "pred_cluster_size_min",
    "pred_cluster_size_median",
    "pred_cluster_size_max",
]

_GROUPED_CV_STRATEGIES = {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [cross-val] {message}", flush=True)


# ── Result containers ──────────────────────────────────────────────────────

@dataclass
class FoldResult:
    fold_index: int
    output_dir: str
    elapsed_seconds: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class CVSummary:
    n_splits: int
    fold_results: list[FoldResult]
    per_dataset: dict[str, dict[str, Any]]
    overall: dict[str, Any]
    output_dir: str


# ── Aggregation helpers ────────────────────────────────────────────────────

def _aggregate_metric(values: list[float]) -> dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "n": len(values),
    }


def _compute_win_rates(
    per_dataset_fold_metrics: dict[str, list[tuple[int, dict[str, float]]]],
    metric_key: str = "ari_selected",
) -> dict[str, float]:
    """For each dataset, compute how often it has the highest metric across folds.

    Returns per-fold win-rates: fold_index -> fraction of datasets where it won.
    Useful for identifying whether a particular fold is consistently best/worst.
    """
    fold_wins: dict[int, int] = {}
    seen_fold_indices: set[int] = set()
    n_datasets = 0

    for fold_list in per_dataset_fold_metrics.values():
        if not fold_list:
            continue
        fold_indices = [int(fi) for fi, _ in fold_list]
        seen_fold_indices.update(fold_indices)
        n_datasets += 1
        values = [fm.get(metric_key, float("-inf")) for _, fm in fold_list]
        best_fold = fold_indices[int(np.argmax(values))]
        fold_wins[best_fold] = fold_wins.get(best_fold, 0) + 1

    if n_datasets == 0 or not seen_fold_indices:
        return {}

    return {
        f"fold_{i}": fold_wins.get(i, 0) / n_datasets
        for i in sorted(seen_fold_indices)
    }


def _build_per_dataset_summary(
    fold_results: list[FoldResult],
) -> dict[str, dict[str, Any]]:
    """Aggregate validation metrics per dataset across folds."""
    # Collect: dataset_name -> [(fold_index, fold_metrics), ...]
    per_dataset_folds: dict[str, list[tuple[int, dict[str, float]]]] = {}

    for fr in fold_results:
        for ds_name, ds_diag in fr.diagnostics.items():
            val_metrics = ds_diag.get("val", {})
            if not val_metrics:
                continue
            per_dataset_folds.setdefault(ds_name, []).append((int(fr.fold_index), val_metrics))

    summary: dict[str, dict[str, Any]] = {}
    for ds_name, fold_entries in per_dataset_folds.items():
        ds_summary: dict[str, Any] = {"n_folds_with_data": len(fold_entries)}
        fold_metrics_list = [fm for _, fm in fold_entries]
        # Per-metric aggregation
        for key in _VAL_METRIC_KEYS:
            values = [fm[key] for fm in fold_metrics_list if key in fm]
            if values:
                ds_summary[key] = _aggregate_metric(values)
        # Per-fold raw values for downstream analysis
        ds_summary["per_fold"] = [
            {
                "fold_index": int(fold_index),
                **{k: v for k, v in fm.items() if k in _VAL_METRIC_KEYS},
            }
            for fold_index, fm in fold_entries
        ]
        summary[ds_name] = ds_summary

    return summary


def _build_overall_summary(
    per_dataset: dict[str, dict[str, Any]],
    fold_results: list[FoldResult],
) -> dict[str, Any]:
    """Compute macro-averaged metrics across all datasets."""
    overall: dict[str, Any] = {}

    for key in _VAL_METRIC_KEYS:
        # Collect per-dataset means
        ds_means = []
        for ds_name, ds_info in per_dataset.items():
            if key in ds_info and "mean" in ds_info[key]:
                ds_means.append(ds_info[key]["mean"])
        if ds_means:
            overall[f"macro_{key}"] = _aggregate_metric(ds_means)

    # Win rates
    per_dataset_folds: dict[str, list[tuple[int, dict[str, float]]]] = {}
    for fr in fold_results:
        for ds_name, ds_diag in fr.diagnostics.items():
            val_metrics = ds_diag.get("val", {})
            if val_metrics:
                per_dataset_folds.setdefault(ds_name, []).append((int(fr.fold_index), val_metrics))
    overall["win_rates"] = _compute_win_rates(per_dataset_folds)

    # Timing
    elapsed = [fr.elapsed_seconds for fr in fold_results]
    overall["timing"] = {
        "total_seconds": float(sum(elapsed)),
        "mean_per_fold_seconds": float(np.mean(elapsed)),
        "per_fold_seconds": elapsed,
    }

    return overall


# ── Main entry ─────────────────────────────────────────────────────────────

def run_cross_validation(
    cfg: PipelineConfig,
    *,
    output_dir: str | Path | None = None,
    folds: list[int] | None = None,
) -> CVSummary:
    """Run the pipeline across all CV folds and aggregate results.

    Parameters
    ----------
    cfg:
        Base pipeline config. ``data.cv_fold_index`` will be overridden
        per fold; ``data.split_strategy`` must be an identity-grouped-CV
        variant.
    output_dir:
        Root directory for cross-val outputs.  Defaults to
        ``{cfg.logging.save_dir}/cross_val``.
    folds:
        Specific fold indices to run.  Defaults to ``range(cv_n_splits)``.
    """
    strategy = str(cfg.data.split_strategy).strip().lower()
    if strategy not in _GROUPED_CV_STRATEGIES:
        raise ValueError(
            "run_cross_validation requires identity-grouped CV split strategy, got "
            f"data.split_strategy='{cfg.data.split_strategy}'. "
            "Use one of: identity_group_kfold, identity_kfold, group_kfold, kfold."
        )

    n_splits = int(cfg.data.cv_n_splits)
    if n_splits < 2:
        raise ValueError(f"cv_n_splits must be >= 2 for cross-validation, got {n_splits}")

    fold_indices = list(folds) if folds is not None else list(range(n_splits))
    for fi in fold_indices:
        if fi < 0 or fi >= n_splits:
            raise ValueError(f"Fold index {fi} out of range [0, {n_splits})")

    cv_root = ensure_dir(
        Path(output_dir) if output_dir else Path(cfg.logging.save_dir) / "cross_val"
    )

    _log(f"Starting {len(fold_indices)}-fold cross-validation (n_splits={n_splits})")
    _log(f"Output directory: {cv_root}")

    fold_results: list[FoldResult] = []

    for fold_index in fold_indices:
        _log(f"{'=' * 60}")
        _log(f"Fold {fold_index + 1}/{n_splits} (index={fold_index})")
        _log(f"{'=' * 60}")

        # Deep-copy config and override fold-specific fields
        fold_cfg = copy.deepcopy(cfg)
        fold_cfg.data.cv_fold_index = fold_index
        fold_out = ensure_dir(cv_root / f"fold_{fold_index}")
        fold_cfg.logging.save_dir = str(fold_out)

        t0 = time.perf_counter()
        run_pipeline(fold_cfg)
        elapsed = time.perf_counter() - t0

        # Load diagnostics from the fold's output
        diagnostics = _load_fold_diagnostics(fold_out)

        result = FoldResult(
            fold_index=fold_index,
            output_dir=str(fold_out),
            elapsed_seconds=elapsed,
            diagnostics=diagnostics,
        )
        fold_results.append(result)

        # Log fold summary
        for ds_name, ds_diag in diagnostics.items():
            val = ds_diag.get("val", {})
            ari = val.get("ari_selected", "N/A")
            f1 = val.get("bcubed_f1", "N/A")
            _log(f"  [{ds_name}] ari_selected={ari}  bcubed_f1={f1}")

        _log(f"Fold {fold_index} completed in {elapsed:.1f}s")

    # Aggregate
    _log("Aggregating cross-validation results...")
    per_dataset = _build_per_dataset_summary(fold_results)
    overall = _build_overall_summary(per_dataset, fold_results)

    cv_summary = CVSummary(
        n_splits=n_splits,
        fold_results=fold_results,
        per_dataset=per_dataset,
        overall=overall,
        output_dir=str(cv_root),
    )

    # Write summary JSON
    report = _build_report_dict(cv_summary)
    write_json(cv_root / "cv_summary.json", report)
    _log(f"CV summary written to {cv_root / 'cv_summary.json'}")

    # Print human-readable summary
    _print_summary(cv_summary)

    return cv_summary


def _load_fold_diagnostics(fold_out: Path) -> dict[str, Any]:
    """Load per-dataset diagnostics from a completed fold run."""
    summary_path = fold_out / "summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    # Fallback: look for individual dataset diagnostics
    diagnostics: dict[str, Any] = {}
    for diag_file in fold_out.glob("*/diagnostics.json"):
        ds_name = diag_file.parent.name
        with diag_file.open("r", encoding="utf-8") as f:
            diagnostics[ds_name] = json.load(f)
    return diagnostics


def _build_report_dict(summary: CVSummary) -> dict[str, Any]:
    """Serialize CVSummary to a JSON-compatible dict."""
    return {
        "n_splits": summary.n_splits,
        "output_dir": summary.output_dir,
        "folds": [
            {
                "fold_index": fr.fold_index,
                "output_dir": fr.output_dir,
                "elapsed_seconds": fr.elapsed_seconds,
            }
            for fr in summary.fold_results
        ],
        "per_dataset": summary.per_dataset,
        "overall": summary.overall,
    }


def _print_summary(summary: CVSummary) -> None:
    """Print a human-readable CV summary to stdout."""
    _log("=" * 60)
    _log("CROSS-VALIDATION SUMMARY")
    _log("=" * 60)

    for ds_name, ds_info in sorted(summary.per_dataset.items()):
        _log(f"\nDataset: {ds_name}")
        _log(f"  Folds with data: {ds_info.get('n_folds_with_data', '?')}")
        for key in _VAL_METRIC_KEYS:
            if key in ds_info:
                agg = ds_info[key]
                _log(
                    f"  {key:25s}: "
                    f"{agg['mean']:.4f} +/- {agg['std']:.4f}  "
                    f"[{agg['min']:.4f}, {agg['max']:.4f}]"
                )

    overall = summary.overall
    _log(f"\nOverall (macro-averaged across {len(summary.per_dataset)} datasets):")
    for key in _VAL_METRIC_KEYS:
        macro_key = f"macro_{key}"
        if macro_key in overall:
            agg = overall[macro_key]
            _log(
                f"  {key:25s}: "
                f"{agg['mean']:.4f} +/- {agg['std']:.4f}"
            )

    win_rates = overall.get("win_rates", {})
    if win_rates:
        _log("\nFold win rates (fraction of datasets where fold had best ari_selected):")
        for fold_key, rate in sorted(win_rates.items()):
            _log(f"  {fold_key}: {rate:.2%}")

    timing = overall.get("timing", {})
    if timing:
        _log(f"\nTotal time: {timing.get('total_seconds', 0):.1f}s")
        _log(f"Mean per fold: {timing.get('mean_per_fold_seconds', 0):.1f}s")


# ── CLI entry ──────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-validation across all CV folds"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for CV results",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Comma-separated fold indices to run (e.g. '0,2,4'). Default: all.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    folds = None
    if args.folds:
        folds = [int(x.strip()) for x in args.folds.split(",")]

    run_cross_validation(
        cfg,
        output_dir=args.output_dir,
        folds=folds,
    )


if __name__ == "__main__":
    main()
