"""WildFusion pipeline CLI — Luigi-based with cached artifacts."""

import multiprocessing

import typer
import yaml
import luigi
from pathlib import Path

# Luigi forks workers by default; CUDA cannot reinitialize in forked children.
# Setting start method to 'spawn' avoids "Cannot re-initialize CUDA in forked
# subprocess" errors when multiple Luigi workers run GPU tasks.
multiprocessing.set_start_method("spawn", force=True)

app = typer.Typer(help="WildFusion clustering pipeline for AnimalCLEF2026.")

# Default config path (next to pyproject.toml)
_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "species_config.yaml"


def _load_species_config(config_path: Path, species_name: str) -> dict:
    """Load per-species config, merging defaults with species overrides."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    defaults = raw.get("defaults", {})
    overrides = raw.get("species", {}).get(species_name, {})
    return {**defaults, **overrides}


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
    config: Path = typer.Option(
        _DEFAULT_CONFIG, help="Species config YAML (per-species param overrides)"
    ),
    shortlist_b: int = typer.Option(None, "--shortlist-B", help="Top-B shortlist size"),
    threshold: float = typer.Option(None, help="Gallery matching threshold"),
    min_cluster_size: int = typer.Option(None, help="HDBSCAN min cluster size"),
    num_shards: int = typer.Option(
        None,
        "--num-shards",
        help="Number of shards for LightGlue scoring (crash recovery)",
    ),
    cluster_method: str = typer.Option(
        None,
        "--cluster-method",
        help="Clustering method: hdbscan or louvain",
    ),
    knn_k: int = typer.Option(
        None,
        "--knn-k",
        help="Top-K neighbors for Louvain kNN graph",
    ),
    louvain_resolution: float = typer.Option(
        None,
        "--louvain-resolution",
        help="Louvain resolution (higher = more clusters)",
    ),
    workers: int = typer.Option(
        4, help="Parallel Luigi workers (GPU tasks auto-serialize via resource lock)"
    ),
):
    """Run full pipeline for one species (extract -> calibrate -> fuse -> cluster).

    Parameters are resolved in order: CLI flags > species_config.yaml > built-in defaults.
    Luigi skips tasks whose outputs already exist, so re-running with a
    different --threshold only re-runs clustering (seconds, not minutes).
    """
    from .tasks.cluster import GalleryMatchAndCluster

    cfg = _load_species_config(config, species_name)

    task = GalleryMatchAndCluster(
        species=species_name,
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        threshold=threshold if threshold is not None else cfg.get("threshold", 0.5),
        min_cluster_size=min_cluster_size
        if min_cluster_size is not None
        else cfg.get("min_cluster_size", 2),
        shortlist_B=shortlist_b
        if shortlist_b is not None
        else cfg.get("shortlist_B", 20),
        num_shards=num_shards if num_shards is not None else cfg.get("num_shards", 1),
        cluster_method=cluster_method
        if cluster_method is not None
        else cfg.get("cluster_method", "hdbscan"),
        knn_k=knn_k if knn_k is not None else cfg.get("knn_k", 15),
        louvain_resolution=louvain_resolution
        if louvain_resolution is not None
        else cfg.get("louvain_resolution", 1.0),
        extractor_weights=cfg.get("extractor_weights", {}),
    )
    _build(task, workers)


@app.command()
def merge(
    data_root: Path = typer.Option(..., help="Path to competition data root"),
    artifact_root: Path = typer.Option(
        Path("artifacts"), help="Artifact output directory"
    ),
    config: Path = typer.Option(
        _DEFAULT_CONFIG, help="Species config YAML (per-species param overrides)"
    ),
    threshold: float = typer.Option(None, help="Gallery matching threshold"),
    min_cluster_size: int = typer.Option(None, help="HDBSCAN min cluster size"),
    cluster_method: str = typer.Option(
        None,
        "--cluster-method",
        help="Clustering method override for all species: hdbscan or louvain",
    ),
    knn_k: int = typer.Option(
        None,
        "--knn-k",
        help="Top-K neighbors for Louvain kNN graph (override for all species)",
    ),
    louvain_resolution: float = typer.Option(
        None,
        "--louvain-resolution",
        help="Louvain resolution override for all species",
    ),
    workers: int = typer.Option(
        4, help="Parallel Luigi workers (GPU tasks auto-serialize via resource lock)"
    ),
):
    """Merge per-species results into final submission.csv.

    Reads per-species shortlist_B, num_shards, and cluster_method from config
    so each species can have different settings. If per-species results don't
    exist yet, runs the full pipeline first.
    """
    from .tasks.submission import MergeSubmission
    from .tasks.base import ALL_SPECIES

    cfg_all = {}
    with open(config) as f:
        raw = yaml.safe_load(f)
    defaults = raw.get("defaults", {})
    for sp in ALL_SPECIES:
        overrides = raw.get("species", {}).get(sp, {})
        cfg_all[sp] = {**defaults, **overrides}

    task = MergeSubmission(
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        threshold=threshold
        if threshold is not None
        else defaults.get("threshold", 0.5),
        min_cluster_size=min_cluster_size
        if min_cluster_size is not None
        else defaults.get("min_cluster_size", 2),
        species_configs=cfg_all,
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
    config: Path = typer.Option(
        _DEFAULT_CONFIG, help="Species config YAML (per-species param overrides)"
    ),
    shortlist_b: int = typer.Option(None, "--shortlist-B", help="Top-B shortlist size"),
    num_shards: int = typer.Option(None, "--num-shards", help="Total number of shards"),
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

    cfg = _load_species_config(config, species_name)

    tasks = [
        ScoreExtractorShard(
            species=species_name,
            data_root=str(data_root),
            artifact_root=str(artifact_root),
            extractor_name=name,
            shortlist_B=shortlist_b
            if shortlist_b is not None
            else cfg.get("shortlist_B", 20),
            shard=shard_index,
            num_shards=num_shards
            if num_shards is not None
            else cfg.get("num_shards", 10),
        )
        for name in EXTRACTOR_NAMES
    ]
    _build(tasks, workers)


def main():
    app()
