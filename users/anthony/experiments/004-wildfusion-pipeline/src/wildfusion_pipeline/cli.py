"""WildFusion pipeline CLI — Luigi-based with cached artifacts."""

import multiprocessing

import typer
import luigi
from pathlib import Path

# Luigi forks workers by default; CUDA cannot reinitialize in forked children.
# Setting start method to 'spawn' avoids "Cannot re-initialize CUDA in forked
# subprocess" errors when multiple Luigi workers run GPU tasks.
multiprocessing.set_start_method("spawn", force=True)

app = typer.Typer(help="WildFusion clustering pipeline for AnimalCLEF2026.")


def _build(tasks, workers: int):
    """Run Luigi tasks and exit non-zero on failure.

    Configures a single GPU resource so GPU-bound tasks (ExtractFeatures,
    ScoreExtractorShard) serialize on the GPU while CPU-only tasks
    (calibration, fusion, clustering) run in parallel across workers.
    """
    if not isinstance(tasks, list):
        tasks = [tasks]
    luigi.configuration.get_config().set("resources", "gpu", "1")
    success = luigi.build(tasks, local_scheduler=True, workers=workers)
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
    num_shards: int = typer.Option(
        1,
        "--num-shards",
        help="Number of shards for LightGlue scoring (crash recovery)",
    ),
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
        num_shards=num_shards,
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
    num_shards: int = typer.Option(
        1,
        "--num-shards",
        help="Number of shards for LightGlue scoring (crash recovery)",
    ),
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
        num_shards=num_shards,
    )
    _build(task, workers)


@app.command()
def shard(
    species_name: str = typer.Argument(..., help="Species/dataset name"),
    shard_index: int = typer.Argument(..., help="Shard index (0-based)"),
    data_root: Path = typer.Option(..., help="Path to competition data root"),
    artifact_root: Path = typer.Option(
        Path("artifacts"), help="Artifact output directory"
    ),
    shortlist_b: int = typer.Option(20, "--shortlist-B", help="Top-B shortlist size"),
    num_shards: int = typer.Option(10, "--num-shards", help="Total number of shards"),
    workers: int = typer.Option(
        4, help="Parallel Luigi workers (GPU tasks auto-serialize via resource lock)"
    ),
):
    """Run LightGlue scoring for a single shard across all extractors.

    Designed for SLURM array jobs: each array task runs one shard index.
    Prerequisites (features, calibration, priority pairs) are built
    automatically if missing.

    Example (array job):
        sbatch --array=0-9 jobs/run-shards.sbatch LynxID2025
    """
    from .tasks.base import EXTRACTOR_NAMES
    from .tasks.similarity import ScoreExtractorShard

    tasks = [
        ScoreExtractorShard(
            species=species_name,
            data_root=str(data_root),
            artifact_root=str(artifact_root),
            extractor_name=name,
            shortlist_B=shortlist_b,
            shard=shard_index,
            num_shards=num_shards,
        )
        for name in EXTRACTOR_NAMES
    ]
    _build(tasks, workers)


def main():
    app()
