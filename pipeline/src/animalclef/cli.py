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


def main() -> None:
    app()
