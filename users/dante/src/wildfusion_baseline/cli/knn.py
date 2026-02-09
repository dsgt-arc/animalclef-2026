from pathlib import Path
from typing import Optional

import luigi
import typer

from ..artifacts import copy_artifacts
from ..image_dataset import resolve_mask_settings
from ..tasks import EvaluateModel
from ..token_pooling import (
    TOKEN_REDUCE_OPTIONS,
    TOKEN_SOURCE_OPTIONS,
    validate_token_pooling_for_extractors,
)
from ..timing import timing_json_path_for_output
from .app import app


@app.command()
def knn(
    data_root: str = typer.Option("~/scratch/animalclef", "--data-root", "-d", help="Root directory for data storage"),
    dataset: str = typer.Option(
        "WhaleSharkID",
        "--dataset",
        help=(
            "WildlifeDatasets dataset name/alias (e.g., WhaleSharkID, GiraffeZebraID; "
            "aliases: gzgc, whaleshark)"
        ),
    ),
    use_bbox: bool = typer.Option(
        False,
        "--use-bbox",
        help="Use COCO bounding boxes for WhaleSharkID and GiraffeZebraID (GZGC).",
    ),
    mask_source: str = typer.Option(
        "none",
        "--mask-source",
        help="Mask source (none/sam3).",
    ),
    mask_mode: str = typer.Option(
        "mask",
        "--mask-mode",
        help="Mask mode for SAM3 (mask/mask-crop).",
    ),
    mask_prompt: Optional[str] = typer.Option(
        None,
        "--mask-prompt",
        help="Text prompt used for SAM3 masks (defaults to dataset prompts when omitted).",
    ),
    mask_cache_dir: str = typer.Option(
        None,
        "--mask-cache-dir",
        help="Optional SAM3 mask cache root override.",
    ),
    extractor: str = typer.Option("megadescriptor-l-384", "--extractor", "-e", help="Feature extractor name"),
    similarity: str = typer.Option("cosine", "--similarity", "-s", help="Similarity metric"),
    calibration: str = typer.Option("isotonic", "--calibration", "-c", help="Calibration method (none/isotonic/logistic)"),
    k: int = typer.Option(1, "--k", help="Number of nearest neighbors"),
    mu: float = typer.Option(0.5, "--mu", help="Local matcher confidence threshold (µ)"),
    token_source: str = typer.Option(
        "auto",
        "--token-source",
        help=f"Token source ({', '.join(TOKEN_SOURCE_OPTIONS)})",
    ),
    token_reduce: str = typer.Option(
        "auto",
        "--token-reduce",
        help=f"Token reduction ({', '.join(TOKEN_REDUCE_OPTIONS)})",
    ),
    train_ratio: float = typer.Option(0.8, "--train-ratio", "--train", help="Closed-set train ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test", "--val-test", help="Portion of held-out test used as validation"),
    split_seed: int = typer.Option(0, "--seed", help="Split seed"),
    max_identities: int = typer.Option(None, "--max-identities", help="Limit to N most common identities (for faster training)"),
    max_images: int = typer.Option(None, "--max-images", help="Limit to N images per identity (reduces dataset size)"),
    num_workers: int = typer.Option(32, "--num-workers", help="Number of data loading workers"),
    artifacts_dir: str = typer.Option(
        None,
        "--artifacts-dir",
        "-a",
        help="Optional directory to copy result + timing JSONs into",
    ),
):
    """Run basic k-NN classification pipeline."""
    try:
        token_source, token_reduce = validate_token_pooling_for_extractors(
            [extractor],
            token_source,
            token_reduce,
        )
        mask_source, mask_mode, mask_prompt = resolve_mask_settings(
            mask_source,
            mask_mode,
            mask_prompt,
            use_bbox,
            dataset,
        )
    except ValueError as exc:
        typer.secho(f"[X] INVALID: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)

    mask_mode = mask_mode or "mask"
    if mask_source == "none":
        mask_prompt = None

    typer.echo("=" * 80)
    typer.echo("k-NN Pipeline Configuration")
    typer.echo("=" * 80)
    typer.echo(f"Data Root:            {data_root}")
    typer.echo(f"Dataset:              {dataset}")
    typer.echo(f"Use BBox:             {use_bbox}")
    display_mask_mode = mask_mode if mask_source == "sam3" else "-"
    display_mask_prompt = mask_prompt if mask_source == "sam3" else "-"
    typer.echo(f"Mask Source:          {mask_source}")
    typer.echo(f"Mask Mode:            {display_mask_mode}")
    typer.echo(f"Mask Prompt:          {display_mask_prompt}")
    typer.echo(f"Mask Cache Dir:       {mask_cache_dir or '-'}")
    typer.echo(f"Extractor:            {extractor}")
    typer.echo(f"Similarity:           {similarity}")
    typer.echo(f"Calibration Method:   {calibration}")
    typer.echo(f"k-NN:                 {k}")
    typer.echo(f"µ (local matchers):   {mu}")
    typer.echo(f"Token Source:         {token_source}")
    typer.echo(f"Token Reduction:      {token_reduce}")
    test_pool = 1.0 - train_ratio
    typer.echo(f"Train Ratio:          {train_ratio}")
    typer.echo(
        f"Val/Test within test pool: {val_ratio_of_test}/{1 - val_ratio_of_test} "
        f"(final val share {test_pool * val_ratio_of_test:.2f}, test share {test_pool * (1 - val_ratio_of_test):.2f})"
    )
    typer.echo(f"Split Seed:           {split_seed}")
    typer.echo(f"Num Workers:          {num_workers}")
    typer.echo(f"Artifacts Dir:        {artifacts_dir or '-'}")
    typer.echo("=" * 80)

    task = EvaluateModel(
        data_root=data_root,
        dataset=dataset,
        extractor_name=extractor,
        similarity_name=similarity,
        calibration_name=calibration,
        k=k,
        mu=mu,
        token_source=token_source,
        token_reduce=token_reduce,
        train_ratio=train_ratio,
        val_ratio_of_test=val_ratio_of_test,
        split_seed=split_seed,
        max_identities=max_identities,
        max_images_per_identity=max_images,
        num_workers=num_workers,
        use_bbox=use_bbox,
        mask_source=mask_source,
        mask_mode=mask_mode,
        mask_prompt=mask_prompt,
        mask_cache_dir=mask_cache_dir,
    )
    luigi.build([task], local_scheduler=True)

    if artifacts_dir:
        output_path = task.output().path
        timing_path = timing_json_path_for_output(output_path)
        copied = copy_artifacts(artifacts_dir, [output_path, timing_path])
        if copied:
            target_dir = Path(artifacts_dir).expanduser()
            typer.secho(
                f"[Artifacts] copied {len(copied)} file(s) to {target_dir}",
                fg=typer.colors.GREEN,
            )