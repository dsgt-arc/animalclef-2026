from pathlib import Path
from typing import Optional

import luigi
import typer

from ..artifacts import copy_artifacts
from ..image_dataset import resolve_mask_settings
from ..tasks import TuneMu
from ..token_pooling import (
    TOKEN_REDUCE_OPTIONS,
    TOKEN_SOURCE_OPTIONS,
    validate_token_pooling_for_extractors,
)
from ..timing import timing_json_path_for_output
from .app import app


@app.command()
def tune_mu(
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
    pipelines: str = typer.Option(
        "superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr",
        "--pipelines",
        "-p",
        help="Comma-separated pipelines to tune",
    ),
    mu_candidates: str = typer.Option("0.2,0.4,0.5,0.6,0.8", "--mu-grid", help="Comma-separated µ candidates"),
    train_ratio: float = typer.Option(0.8, "--train-ratio", "--train", help="Train ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test", "--val-test", help="Portion of held-out test used as validation"),
    split_seed: int = typer.Option(0, "--seed", help="Split seed"),
    max_identities: int = typer.Option(None, "--max-identities", help="Limit to N most common identities"),
    max_images: int = typer.Option(None, "--max-images", help="Limit to N images per identity"),
    k: int = typer.Option(1, "--k", help="k for k-NN accuracy during tuning"),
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
    num_workers: int = typer.Option(32, "--num-workers", help="Number of data loading workers"),
    artifacts_dir: str = typer.Option(
        None,
        "--artifacts-dir",
        "-a",
        help="Optional directory to copy result + timing JSONs into",
    ),
):
    """Tune µ thresholds on val vs. train for local pipelines."""
    pipelines_list = [x.strip() for x in pipelines.split(",")]
    mu_list = [float(x.strip()) for x in mu_candidates.split(",")]

    try:
        token_source, token_reduce = validate_token_pooling_for_extractors(
            pipelines_list,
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

    typer.secho("\nµ Tuning Configuration", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"Dataset:              {dataset}")
    typer.echo(f"Use BBox:             {use_bbox}")
    display_mask_mode = mask_mode if mask_source == "sam3" else "-"
    display_mask_prompt = mask_prompt if mask_source == "sam3" else "-"
    typer.echo(f"Mask Source:          {mask_source}")
    typer.echo(f"Mask Mode:            {display_mask_mode}")
    typer.echo(f"Mask Prompt:          {display_mask_prompt}")
    typer.echo(f"Mask Cache Dir:       {mask_cache_dir or '-'}")
    typer.echo(f"Pipelines:            {pipelines_list}")
    typer.echo(f"µ grid:               {mu_list}")
    typer.echo(f"Train ratio:          {train_ratio}")
    typer.echo(f"Val ratio of test:    {val_ratio_of_test}")
    typer.echo(f"Split seed:           {split_seed}")
    typer.echo(f"Token Source:         {token_source}")
    typer.echo(f"Token Reduction:      {token_reduce}")
    typer.echo(f"Num Workers:          {num_workers}")
    typer.echo(f"Artifacts Dir:        {artifacts_dir or '-'}")

    task = TuneMu(
        data_root=data_root,
        dataset=dataset,
        pipelines_to_tune=pipelines_list,
        mu_candidates=mu_list,
        train_ratio=train_ratio,
        val_ratio_of_test=val_ratio_of_test,
        split_seed=split_seed,
        max_identities=max_identities,
        max_images_per_identity=max_images,
        k=k,
        token_source=token_source,
        token_reduce=token_reduce,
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