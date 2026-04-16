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


def main() -> None:
    app()
