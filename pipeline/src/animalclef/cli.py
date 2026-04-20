"""Typer CLI for the AnimalCLEF 2026 pipeline.

Subcommands
-----------
::

    animalclef species <name> --data-root ... [--limit N]   Per-species DAG
    animalclef merge         --data-root ...                Merge CSVs

Dispatch
--------
::

    cli.species  ──►  species.base.get_species_task(name)  ──►  Luigi DAG
                                    │
                                    ▼
           registry:  LynxID2025 / SalamanderID2025 / SeaTurtleID2022 / ...
                      (falls back to generic BuildSpeciesSubmission)

Luigi's output-as-cache model means deleting a single stage's artefact
directory and rerunning the same CLI replays only that stage and anything
downstream; everything else stays cached. See ``pipeline/README.md`` for
restart recipes and the per-stage artefact path table.

Start method
------------
``multiprocessing.set_start_method("spawn")`` is set at import time so Luigi
workers don't inherit a forked CUDA context (which would crash on first GPU
touch). This MUST happen before any ``import torch`` that touches CUDA.
"""

from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Any, Dict

import json

# Luigi workers inherit the multiprocessing start method. On Linux the default
# is "fork", which breaks CUDA ("Cannot re-initialize CUDA in forked
# subprocess"). Setting "spawn" here is a hard requirement and must happen
# before any CUDA initialization.
try:
    multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:  # pragma: no cover — already set by host process
    pass

import luigi
import typer
import yaml


app = typer.Typer(help="AnimalCLEF 2026 pipeline CLI.", add_completion=False)

_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "species_config.yaml"


def _load_species_config(config_path: Path, species_name: str) -> Dict[str, Any]:
    """Merge ``defaults`` and ``species.<name>`` overrides from the YAML config."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    defaults = raw.get("defaults", {}) or {}
    overrides = (raw.get("species", {}) or {}).get(species_name, {}) or {}
    return {**defaults, **overrides}


def _build(tasks, workers: int) -> None:
    """Run the given Luigi tasks with a single-GPU resource budget."""
    if not isinstance(tasks, list):
        tasks = [tasks]
    luigi.configuration.get_config().set("resources", "gpu", "1")
    success = luigi.build(tasks, local_scheduler=True, workers=workers)
    if not success:
        raise typer.Exit(1)


@app.command()
def species(
    species_name: str = typer.Argument(..., help="Species/dataset name"),
    data_root: Path = typer.Option(..., help="Competition data root"),
    artifact_root: Path = typer.Option(
        Path("artifacts"), help="Artifact output directory"
    ),
    config: Path = typer.Option(_DEFAULT_CONFIG, help="Species config YAML"),
    workers: int = typer.Option(
        4, help="Parallel Luigi workers; GPU tasks serialise via resources lock"
    ),
    limit: int = typer.Option(
        0,
        help="Smoke-test: keep first N rows per species/split (0 = all rows)",
    ),
):
    """Run the full per-species pipeline (extract -> retrieve -> match -> score -> cluster -> submit)."""
    from .species.base import get_species_task

    cfg = _load_species_config(config, species_name)
    task = get_species_task(
        species=species_name,
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        config_path=str(config),
        cfg=cfg,
        limit=int(limit),
    )
    _build(task, workers)


@app.command()
def merge(
    data_root: Path = typer.Option(..., help="Competition data root"),
    artifact_root: Path = typer.Option(
        Path("artifacts"), help="Artifact output directory"
    ),
    config: Path = typer.Option(_DEFAULT_CONFIG, help="Species config YAML"),
    workers: int = typer.Option(4, help="Parallel Luigi workers"),
    limit: int = typer.Option(
        0,
        help="Smoke-test: keep first N rows per species/split (0 = all rows)",
    ),
):
    """Merge all per-species submissions into a single submission.csv."""
    from .tasks.submission import MergeSubmission

    task = MergeSubmission(
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        config_path=str(config),
        limit=int(limit),
    )
    _build(task, workers)


@app.command("pair-model")
def pair_model(
    data_root: Path = typer.Option(..., help="Competition data root"),
    artifact_root: Path = typer.Option(
        Path("artifacts"), help="Artifact output directory"
    ),
    config: Path = typer.Option(_DEFAULT_CONFIG, help="Species config YAML"),
    workers: int = typer.Option(4, help="Parallel Luigi workers"),
    limit: int = typer.Option(
        0,
        help="Smoke-test: keep first N rows per species/split (0 = all rows)",
    ),
):
    """Fit the shared pair model once before per-species production fan-out."""
    from .tasks.calibration import FitPairModel

    task = FitPairModel(
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        config_path=str(config),
        limit=int(limit),
    )
    _build(task, workers)


@app.command("make-dev-root")
def make_dev_root_cmd(
    source_root: Path = typer.Option(..., help="Full competition data root"),
    output_root: Path = typer.Option(..., help="Derived dev data root to create"),
    fraction: float = typer.Option(0.10, help="Target fraction of labeled identities"),
    species_fractions_json: str = typer.Option(
        "",
        help="Optional JSON mapping of per-species labeled-identity fractions",
    ),
    seed: int = typer.Option(42, help="Deterministic split seed"),
    known_frac: float = typer.Option(
        0.60,
        help="Fraction of selected labeled identities kept as known/gallery identities",
    ),
    texas_fraction: float = typer.Option(
        0.10,
        help="Fraction of TexasHornedLizards test images to keep",
    ),
):
    """Create a principled dev data root for fast local ARI + runtime benchmarking."""
    from .devset import make_dev_root

    species_fractions = (
        json.loads(species_fractions_json) if species_fractions_json else None
    )
    manifest = make_dev_root(
        source_root=source_root,
        output_root=output_root,
        fraction=float(fraction),
        species_fractions=species_fractions,
        seed=int(seed),
        known_frac=float(known_frac),
        texas_fraction=float(texas_fraction),
    )
    typer.echo(json.dumps(manifest, indent=2, sort_keys=True))


@app.command("threshold-sweep")
def threshold_sweep_cmd(
    data_root: Path = typer.Option(..., help="Fixed principled dev data root"),
    artifact_root: Path = typer.Option(
        ..., help="Artifact root containing cached scored_pairs.parquet files"
    ),
    config: Path = typer.Option(_DEFAULT_CONFIG, help="Base species config YAML"),
    candidates_jsonl: Path = typer.Option(
        ..., help="JSONL file with one threshold candidate per line"
    ),
    results_path: Path = typer.Option(
        Path("threshold-sweep-results.jsonl"),
        help="Append-only JSONL or CSV results table",
    ),
    summary_path: Path = typer.Option(
        Path("threshold-sweep-summary.json"),
        help="Summary JSON for this sweep run",
    ),
    best_config_out: Path = typer.Option(
        Path("threshold-sweep-best.yaml"),
        help="Concrete YAML config for the best candidate",
    ),
    leiden_seeds: str = typer.Option(
        "",
        help="Optional comma-separated Leiden seeds for robust aggregated evaluation",
    ),
    primary_metric: str = typer.Option(
        "ari_mean",
        help="Metric key used to choose the best candidate in the sweep summary",
    ),
):
    """Evaluate clustering/attachment threshold candidates from cached dev artifacts."""
    from .sweep import run_threshold_sweep

    summary = run_threshold_sweep(
        data_root=data_root,
        artifact_root=artifact_root,
        config_path=config,
        candidates_jsonl=candidates_jsonl,
        results_path=results_path,
        summary_path=summary_path,
        best_config_out=best_config_out,
        leiden_seeds=leiden_seeds,
        primary_metric=primary_metric,
    )
    best = summary["best"]
    typer.echo(json.dumps(summary, indent=2, sort_keys=True))
    typer.echo(f"METRIC ari_mean={best['ari_mean']:.6f}")
    typer.echo(f"METRIC eval_wall_s={best['eval_wall_s']:.6f}")
    typer.echo(f"METRIC truth_rows={best['truth_rows']:.0f}")
    typer.echo(
        f"METRIC candidates_evaluated={float(summary['candidates_evaluated']):.0f}"
    )
    if "ari_mean_min" in best:
        typer.echo(f"METRIC ari_mean_min={best['ari_mean_min']:.6f}")
        typer.echo(f"METRIC ari_mean_max={best['ari_mean_max']:.6f}")
    if summary.get("leiden_seeds"):
        typer.echo(
            f"METRIC leiden_seed_count={float(len(summary['leiden_seeds'])):.0f}"
        )
    for species in ("LynxID2025", "SalamanderID2025", "SeaTurtleID2022"):
        key = f"ari_{species}"
        if key in best:
            typer.echo(f"METRIC {key}={best[key]:.6f}")


@app.command("suggest-lynx-thresholds")
def suggest_lynx_thresholds_cmd(
    results_path: Path = typer.Option(
        ..., help="Threshold-sweep JSONL results history"
    ),
    output_jsonl: Path = typer.Option(..., help="Where to write suggested candidates"),
    batch_size: int = typer.Option(8, help="Number of new candidates to suggest"),
    sample_size: int = typer.Option(
        4096, help="Random sample count for surrogate acquisition search"
    ),
    seed: int = typer.Option(42, help="Random seed"),
    include_baseline: bool = typer.Option(
        True, help="Prepend the current baseline config as candidate 0"
    ),
    include_anchor: bool = typer.Option(
        True, help="Also prepend the original tracked Lynx anchor candidate"
    ),
    required_leiden_seed_count: int = typer.Option(
        0,
        help="If >0, only fit the proposer on results with this Leiden seed count",
    ),
):
    """Suggest a Lynx-focused Bayesian batch from prior sweep results."""
    from .search import suggest_lynx_candidates, write_candidates_jsonl

    candidates = suggest_lynx_candidates(
        results_path,
        batch_size=batch_size,
        sample_size=sample_size,
        seed=seed,
        include_baseline=include_baseline,
        include_anchor=include_anchor,
        required_seed_count=required_leiden_seed_count or None,
    )
    write_candidates_jsonl(candidates, output_jsonl)
    typer.echo(json.dumps(candidates, indent=2, sort_keys=True))


def main() -> None:
    app()
