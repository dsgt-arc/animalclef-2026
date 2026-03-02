"""Wildfusion Playground CLI (luigi + cached artifacts)"""

# leverage multiple processors
import multiprocessing

import typer
import yaml
# build complex piplines of batch jobs
import luigi
from pathlib import Path

# luigi forks workers by default
# CUDA cannot reinitialize in forked children
# set start method to 'spawn' avoids "Cannot re-initialize CUDA in forked
# subprocess" errors when multiple luigi workers run GPU tasks
multiprocessing.set_start_method("spawn", force=True)

app = typer.Typer(help="Wildfusion clustering playground (AnimalCLEF2026)")

# default config path
_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "species_config.yaml"


def _load_species_config(config_path: Path, species_name: str) -> dict:
    """Load per-species config, merging defaults with species overrides"""
    cfg = yaml.safe_load(config_path.read_text()) or {}
    defaults = cfg.get("defaults", {})
    overrides = cfg.get("species", {}).get(species_name, {})
    return {**defaults, **overrides}

def _build(tasks, workers: int):
    """
    Run luigi and exit non-zero on failure

    GPU-bound tasks: (ExtractFeatures, ScoreExtractorShard)
    CPU-only tasks: (calibration, fusion, clustering)

    Configures single GPU resource so GPU-bound tasks serialize on GPU while CPU-only
    tasks run in parallel across workers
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
    """
    Run full pipeline for 1 species (extract -> calibrate -> fuse -> cluster).

    Parameters resolved in order: CLI flags > species_config.yaml > built-in defaults
    Luigi skips tasks whose outputs already exist, so re-running with a
    different --threshold only re-runs clustering (seconds, not minutes).
    """
    from .tasks.cluster import GalleryMatchAndCluster

    # define defaults
    params = {
        "threshold": 0.5,
        "min_cluster_size": 2,
        "shortlist_B": 20,
        "num_shards": 1,
        "cluster_method": "hdbscan",
        "knn_k": 15,
        "louvain_resolution": 1.0,
    }

    # merge config file overrides (overwrite defaults)
    cfg_file = _load_species_config(config, species_name)
    params.update(cfg_file)

    # merge CLI overrides (only if not "None")
    # mapping CLI variable names to task parameter names
    cli_args = {
        "threshold": threshold,
        "min_cluster_size": min_cluster_size,
        "shortlist_B": shortlist_b,
        "num_shards": num_shards,
        "cluster_method": cluster_method,
        "knn_k": knn_k,
        "louvain_resolution": louvain_resolution,
    }
    params.update({k: v for k, v in cli_args.items() if v is not None})

    # initialize task
    task = GalleryMatchAndCluster(
        species=species_name,
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        extractor_weights=params.get("extractor_weights", {}),
        # unpack all params
        **params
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
    """
    Merge per-species results into final submission.csv.

    Reads per-species shortlist_B, num_shards, and cluster_method from config
    so each species can have different settings. If per-species results don't
    exist yet, runs full pipeline first.
    """
    from .tasks.submission import MergeSubmission
    from .tasks.base import ALL_SPECIES

    # build all species configs
    cfg_all = {sp: _load_species_config(config, sp) for sp in ALL_SPECIES}

    # get raw "global" defaults
    raw = yaml.safe_load(config.read_text()) or {}
    defaults = raw.get("defaults", {})

    # build task
    task = MergeSubmission(
        data_root=str(data_root),
        artifact_root=str(artifact_root),
        species_configs=cfg_all,
        threshold=threshold 
        if threshold is not None 
        else defaults.get("threshold", 0.5),
        min_cluster_size=min_cluster_size 
        if min_cluster_size is not None 
        else defaults.get("min_cluster_size", 2),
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
    """
    Run LightGlue scoring for single shard across all extractors

    Designed for SLURM array jobs: each array task runs one shard index
    Prerequisites (features, calibration, priority pairs) built
    automatically if missing.

    Example (array job):
        sbatch --array=0-9 jobs/run-shards.sbatch LynxID2025
    """
    from .tasks.base import EXTRACTOR_NAMES
    from .tasks.similarity import ScoreExtractorShard

    cfg = _load_species_config(config, species_name)

    # params
    common_args = {
        "species": species_name,
        "data_root": str(data_root),
        "artifact_root": str(artifact_root),
        "shard": shard_index,
        "shortlist_B": shortlist_b if shortlist_b is not None else cfg.get("shortlist_B", 20),
        "num_shards": num_shards if num_shards is not None else cfg.get("num_shards", 10), 
    }

    # build tasks
    tasks = [
        ScoreExtractorShard(extractor_name=name, **common_args)
        for name in EXTRACTOR_NAMES
    ]

    _build(tasks, workers)

    def main():
        app()