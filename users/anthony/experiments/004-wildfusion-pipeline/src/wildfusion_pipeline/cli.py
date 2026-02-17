"""WildFusion pipeline CLI — Luigi-based with cached artifacts."""

import typer
import luigi
from pathlib import Path

app = typer.Typer(help="WildFusion clustering pipeline for AnimalCLEF2026.")


def _build(task, workers: int):
    """Run a Luigi task DAG and exit non-zero on failure.

    Configures a single GPU resource so GPU-bound tasks (ExtractFeatures,
    ComputeExtractorScores) serialize on the GPU while CPU-only tasks
    (calibration, fusion, clustering) run in parallel across workers.
    """
    luigi.configuration.get_config().set("resources", "gpu", "1")
    success = luigi.build([task], local_scheduler=True, workers=workers)
    if not success:
        raise typer.Exit(1)


@app.command()
def species(
    species_name: str = typer.Argument(..., help="Species/dataset name"),
    data_root: Path = typer.Option(..., help="Path to competition data root"),
    artifact_root: Path = typer.Option(
        Path("artifacts"), help="Artifact output directory"
    ),
    shortlist_b: int = typer.Option(20, "--shortlist-B", help="Top-B shortlist size"),
    threshold: float = typer.Option(0.5, help="Gallery matching threshold"),
    min_cluster_size: int = typer.Option(2, help="HDBSCAN min cluster size"),
    workers: int = typer.Option(
        4, help="Parallel Luigi workers (GPU tasks auto-serialize via resource lock)"
    ),
):
    """Run full pipeline for one species (extract -> calibrate -> fuse -> cluster).

    Luigi skips tasks whose outputs already exist, so re-running with a
    different --threshold only re-runs clustering (seconds, not minutes).
    """
    from .tasks.cluster import GalleryMatchAndCluster

    task = GalleryMatchAndCluster(
        species=species_name,
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        threshold=threshold,
        min_cluster_size=min_cluster_size,
        shortlist_B=shortlist_b,
    )
    _build(task, workers)


@app.command()
def merge(
    data_root: Path = typer.Option(..., help="Path to competition data root"),
    artifact_root: Path = typer.Option(
        Path("artifacts"), help="Artifact output directory"
    ),
    threshold: float = typer.Option(0.5, help="Gallery matching threshold"),
    min_cluster_size: int = typer.Option(2, help="HDBSCAN min cluster size"),
    shortlist_b: int = typer.Option(20, "--shortlist-B", help="Top-B shortlist size"),
    workers: int = typer.Option(
        4, help="Parallel Luigi workers (GPU tasks auto-serialize via resource lock)"
    ),
):
    """Merge per-species results into final submission.csv.

    If per-species results don't exist yet, runs the full pipeline first.
    """
    from .tasks.submission import MergeSubmission

    task = MergeSubmission(
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        threshold=threshold,
        min_cluster_size=min_cluster_size,
        shortlist_B=shortlist_b,
    )
    _build(task, workers)


def main():
    app()
