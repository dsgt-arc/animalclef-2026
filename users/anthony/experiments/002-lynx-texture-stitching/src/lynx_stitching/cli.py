"""CLI entry points for lynx texture stitching."""

from pathlib import Path
from typing import Optional

import numpy as np
import typer

app = typer.Typer(help="Lynx 3D texture stitching tools")


@app.command()
def prepare(
    dataset: str = typer.Option("czechlynx", help="Dataset name"),
    root: Optional[Path] = typer.Option(None, help="Dataset root path"),
    output: Path = typer.Option(Path("artifacts/prepared"), help="Output directory"),
    size: int = typer.Option(256, help="Output image size"),
    individuals: Optional[str] = typer.Option(
        None, help="Comma-separated list of individual IDs to process"
    ),
    min_images: int = typer.Option(1, help="Minimum images per individual"),
    force: bool = typer.Option(False, help="Re-process even if outputs exist"),
):
    """Prepare dataset for Fauna inference."""
    from .data import prepare_czechlynx

    individual_list = None
    if individuals:
        individual_list = [x.strip() for x in individuals.split(",")]

    if root is None:
        root = Path("data") / dataset

    typer.echo(f"Preparing {dataset} from {root}")
    prepared = prepare_czechlynx(
        root=root,
        output_dir=output,
        size=size,
        individuals=individual_list,
        min_images=min_images,
        force=force,
    )

    typer.echo(f"Prepared {len(prepared)} individuals")
    for identity, images in prepared.items():
        typer.echo(f"  {identity}: {len(images)} images")


@app.command(deprecated=True)
def inference(
    input: Path = typer.Option(
        Path("artifacts/prepared"), help="Input directory with prepared images"
    ),
    output: Path = typer.Option(
        Path("artifacts/fauna_outputs"), help="Output directory"
    ),
    checkpoint: Optional[Path] = typer.Option(None, help="Fauna checkpoint path"),
    config: Optional[Path] = typer.Option(None, help="Fauna config path"),
):
    """Run Fauna inference on prepared images. Use 'infer' instead."""
    import warnings

    warnings.warn("lynx-inference is deprecated, use lynx-infer instead", stacklevel=1)
    from tqdm import tqdm

    from .inference import FaunaInference

    if checkpoint is None:
        checkpoint = Path(
            "vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"
        )

    if not checkpoint.exists():
        typer.echo(f"Checkpoint not found: {checkpoint}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Loading Fauna from {checkpoint}")
    fauna = FaunaInference(checkpoint, config)

    # Find all prepared images
    rgb_files = list(input.rglob("*_rgb.png"))
    typer.echo(f"Found {len(rgb_files)} images")

    for rgb_path in tqdm(rgb_files, desc="Running inference"):
        # Determine output path (preserve directory structure)
        rel_path = rgb_path.relative_to(input)
        out_dir = output / rel_path.parent
        name = rgb_path.stem.replace("_rgb", "")

        # Load and process image
        image = fauna.load_image(rgb_path)

        # Run inference
        outputs = fauna.infer(image)

        # Save outputs
        fauna.save_mesh_obj(outputs["shape"], out_dir / f"{name}_mesh.obj")
        fauna.save_pose(outputs["pose"], out_dir / f"{name}_pose.txt")

        # Render validation image
        renders = fauna.render(outputs, ["shaded"])
        fauna.save_render(renders["shaded"], out_dir / f"{name}_render.png")

    typer.echo(f"Saved outputs to {output}")


@app.command(deprecated=True)
def extract_uv(
    input: Path = typer.Option(
        Path("artifacts/prepared"), help="Input directory with prepared images"
    ),
    fauna_outputs: Path = typer.Option(
        Path("artifacts/fauna_outputs"), help="Fauna outputs directory"
    ),
    output: Path = typer.Option(Path("artifacts/uv_textures"), help="Output directory"),
    checkpoint: Optional[Path] = typer.Option(None, help="Fauna checkpoint path"),
    uv_size: int = typer.Option(512, help="UV texture resolution"),
):
    """Extract UV textures from Fauna outputs. Use 'infer' instead."""
    import warnings

    warnings.warn("lynx-extract-uv is deprecated, use lynx-infer instead", stacklevel=1)
    from tqdm import tqdm

    from .inference import FaunaInference, extract_uv_texture
    from .inference.uv_extract import save_uv_texture, save_visibility_mask

    if checkpoint is None:
        checkpoint = Path(
            "vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"
        )

    typer.echo(f"Loading Fauna from {checkpoint}")
    fauna = FaunaInference(checkpoint)

    # Find all prepared images
    rgb_files = list(input.rglob("*_rgb.png"))
    typer.echo(f"Found {len(rgb_files)} images")

    for rgb_path in tqdm(rgb_files, desc="Extracting UV textures"):
        # Determine paths
        rel_path = rgb_path.relative_to(input)
        out_dir = output / rel_path.parent
        name = rgb_path.stem.replace("_rgb", "")

        # Load image
        image = fauna.load_image(rgb_path)

        # Run inference
        outputs = fauna.infer(image)

        # Extract UV texture
        uv_outputs = extract_uv_texture(
            image.squeeze(1),  # Remove frame dimension
            outputs,
            fauna.ctx,
            uv_resolution=(uv_size, uv_size),
        )

        # Save outputs
        save_uv_texture(uv_outputs["uv_texture"], out_dir / f"{name}_uv.png")
        save_visibility_mask(uv_outputs["visibility"], out_dir / f"{name}_vis.png")

    typer.echo(f"Saved UV textures to {output}")


INFER_SENTINEL = "_done"


def _infer_outputs_exist(out_dir: Path, name: str) -> bool:
    """Check if inference is complete for an image (sentinel file exists)."""
    return (out_dir / f"{name}{INFER_SENTINEL}").exists()


@app.command()
def infer(
    input: Path = typer.Option(
        Path("artifacts/prepared"), help="Input directory with prepared images"
    ),
    output: Path = typer.Option(
        Path("artifacts/fauna_outputs"), help="Output directory"
    ),
    checkpoint: Optional[Path] = typer.Option(None, help="Fauna checkpoint path"),
    config: Optional[Path] = typer.Option(None, help="Fauna config path"),
    uv_size: int = typer.Option(512, help="UV texture resolution"),
    shard: Optional[int] = typer.Option(None, help="Shard index (0-based)"),
    num_shards: Optional[int] = typer.Option(None, help="Total number of shards"),
    force: bool = typer.Option(False, help="Re-process even if outputs exist"),
    dense: bool = typer.Option(
        False, help="Use dense cylindrical UV extraction (MLP only)"
    ),
    hybrid: bool = typer.Option(
        False,
        help="Use hybrid UV extraction (real pixels in cylindrical UV + MLP fallback)",
    ),
    save_mesh: bool = typer.Option(
        False, help="Save mesh OBJ files (useful for debugging, skipped by default)"
    ),
):
    """Run Fauna inference and UV extraction in a single pass."""
    if dense and hybrid:
        typer.echo("--dense and --hybrid are mutually exclusive", err=True)
        raise typer.Exit(1)

    from tqdm import tqdm

    from .inference import FaunaInference, extract_uv_texture
    from .inference.uv_extract import (
        extract_dense_uv_texture,
        extract_hybrid_uv_texture,
        save_uv_texture,
        save_visibility_mask,
    )

    if checkpoint is None:
        checkpoint = Path(
            "vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"
        )

    if not checkpoint.exists():
        typer.echo(f"Checkpoint not found: {checkpoint}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Loading Fauna from {checkpoint}")
    fauna = FaunaInference(checkpoint, config)

    # Find all prepared images
    rgb_files = sorted(input.rglob("*_rgb.png"))
    typer.echo(f"Found {len(rgb_files)} images")

    # Shard the file list if requested
    if (shard is None) != (num_shards is None):
        typer.echo("--shard and --num-shards must be provided together", err=True)
        raise typer.Exit(1)
    if shard is not None and num_shards is not None:
        if num_shards < 1 or shard < 0 or shard >= num_shards:
            typer.echo(f"Invalid shard {shard} for {num_shards} shards", err=True)
            raise typer.Exit(1)
        total = len(rgb_files)
        start = (total * shard) // num_shards
        end = (total * (shard + 1)) // num_shards
        rgb_files = rgb_files[start:end]
        typer.echo(
            f"Shard {shard}/{num_shards}: processing images {start}-{end} ({len(rgb_files)} images)"
        )
        if not rgb_files:
            typer.echo("Shard is empty, nothing to do")
            return

    skipped = 0
    for rgb_path in tqdm(rgb_files, desc="Running inference"):
        rel_path = rgb_path.relative_to(input)
        out_dir = output / rel_path.parent
        name = rgb_path.stem.replace("_rgb", "")

        # Skip if all outputs already exist
        if not force and _infer_outputs_exist(out_dir, name):
            skipped += 1
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        # Load and process image
        image = fauna.load_image(rgb_path)

        # Run inference (once)
        outputs = fauna.infer(image)

        # Save pose, render, and optionally mesh
        fauna.save_pose(outputs["pose"], out_dir / f"{name}_pose.txt")
        renders = fauna.render(outputs, ["shaded"])
        fauna.save_render(renders["shaded"], out_dir / f"{name}_render.png")
        if save_mesh:
            fauna.save_mesh_obj(outputs["shape"], out_dir / f"{name}_mesh.obj")

        # Extract and save UV texture
        if hybrid:
            uv_outputs = extract_hybrid_uv_texture(
                image.squeeze(1),
                outputs,
                fauna.ctx,
                uv_resolution=(uv_size, uv_size),
            )
            save_uv_texture(uv_outputs["uv_texture"], out_dir / f"{name}_uv.png")
            save_visibility_mask(uv_outputs["visibility"], out_dir / f"{name}_vis.png")
        elif dense:
            uv_outputs = extract_dense_uv_texture(
                outputs,
                uv_resolution=(uv_size, uv_size),
            )
            save_uv_texture(uv_outputs["uv_texture"], out_dir / f"{name}_uv.png")
            save_visibility_mask(uv_outputs["uv_mask"], out_dir / f"{name}_vis.png")
        else:
            uv_outputs = extract_uv_texture(
                image.squeeze(1),
                outputs,
                fauna.ctx,
                uv_resolution=(uv_size, uv_size),
            )
            save_uv_texture(uv_outputs["uv_texture"], out_dir / f"{name}_uv.png")
            save_visibility_mask(uv_outputs["visibility"], out_dir / f"{name}_vis.png")

        # Sentinel: written last to mark this image as fully processed
        (out_dir / f"{name}{INFER_SENTINEL}").touch()

    processed = len(rgb_files) - skipped
    if skipped > 0:
        typer.echo(f"Skipped {skipped}, processed {processed}")
    typer.echo(f"Saved outputs to {output}")


@app.command()
def stitch(
    input: Path = typer.Option(
        Path("artifacts/uv_textures"), help="Input directory with UV textures"
    ),
    output: Path = typer.Option(
        Path("artifacts/composite_textures"), help="Output directory"
    ),
    method: str = typer.Option(
        "weighted_average", help="Blending method (weighted_average or poisson)"
    ),
):
    """Stitch UV textures for each individual."""
    import torch
    from PIL import Image
    from tqdm import tqdm

    from .stitching import (
        weighted_blend,
        poisson_blend,
        fill_missing_regions,
        compute_quality_weights,
    )
    from .stitching.blender import save_composite_texture, save_coverage_heatmap

    # Find individuals (subdirectories)
    individuals = [d for d in input.iterdir() if d.is_dir()]
    typer.echo(f"Found {len(individuals)} individuals")

    output.mkdir(parents=True, exist_ok=True)

    for individual_dir in tqdm(individuals, desc="Stitching"):
        identity = individual_dir.name

        # Load UV textures for this individual
        uv_files = sorted(individual_dir.glob("*_uv.png"))
        vis_files = sorted(individual_dir.glob("*_vis.png"))

        if len(uv_files) == 0:
            typer.echo(f"  Skipping {identity}: no UV textures found")
            continue

        # Load textures and visibility
        textures = []
        visibility = []

        for uv_file, vis_file in zip(uv_files, vis_files):
            # Load UV texture
            uv_img = Image.open(uv_file).convert("RGB")
            uv_tensor = torch.from_numpy(np.array(uv_img)).float() / 255.0
            textures.append(uv_tensor.unsqueeze(0))  # Add batch dim

            # Load visibility
            vis_img = Image.open(vis_file).convert("L")
            vis_tensor = torch.from_numpy(np.array(vis_img)).float() / 255.0
            visibility.append(vis_tensor.unsqueeze(0).unsqueeze(-1))

        # Compute quality weights
        weights = []
        for tex, vis in zip(textures, visibility):
            metrics = compute_quality_weights(tex, vis)
            weights.append(metrics.combined)

        # Blend
        if method == "poisson":
            composite = poisson_blend(textures, weights, visibility)
        else:
            composite, total_weight = weighted_blend(textures, weights)

        # Fill missing regions
        uv_mask = torch.ones_like(visibility[0])  # Assume all UV pixels valid
        coverage = (
            total_weight
            if method == "weighted_average"
            else sum((v.squeeze(-1) > 0.5).float() for v in visibility)
        )
        composite = fill_missing_regions(composite, coverage, uv_mask)

        # Save outputs
        save_composite_texture(composite, output / f"{identity}_composite.png")
        save_coverage_heatmap(coverage, output / f"{identity}_coverage.png")

    typer.echo(f"Saved composite textures to {output}")


@app.command()
def pipeline(
    config: Path = typer.Option(Path("config.yaml"), help="Configuration file"),
):
    """Run full texture stitching pipeline."""
    import yaml

    from .pipeline import LynxPipeline

    typer.echo(f"Loading config from {config}")
    with open(config) as f:
        cfg = yaml.safe_load(f)

    pipeline = LynxPipeline(cfg)
    pipeline.run()


# Create standalone apps for each command (for entry points)
prepare_app = typer.Typer()
infer_app = typer.Typer()
inference_app = typer.Typer()
extract_uv_app = typer.Typer()
stitch_app = typer.Typer()
pipeline_app = typer.Typer()


@prepare_app.command()
def _prepare_main(
    dataset: str = typer.Option("czechlynx", help="Dataset name"),
    root: Optional[Path] = typer.Option(None, help="Dataset root path"),
    output: Path = typer.Option(Path("artifacts/prepared"), help="Output directory"),
    size: int = typer.Option(256, help="Output image size"),
    individuals: Optional[str] = typer.Option(
        None, help="Comma-separated list of individual IDs to process"
    ),
    min_images: int = typer.Option(1, help="Minimum images per individual"),
    force: bool = typer.Option(False, help="Re-process even if outputs exist"),
):
    """Prepare dataset for Fauna inference."""
    prepare(dataset, root, output, size, individuals, min_images, force)


@infer_app.command()
def _infer_main(
    input: Path = typer.Option(Path("artifacts/prepared"), help="Input directory"),
    output: Path = typer.Option(
        Path("artifacts/fauna_outputs"), help="Output directory"
    ),
    checkpoint: Optional[Path] = typer.Option(None, help="Fauna checkpoint path"),
    config: Optional[Path] = typer.Option(None, help="Fauna config path"),
    uv_size: int = typer.Option(512, help="UV texture resolution"),
    shard: Optional[int] = typer.Option(None, help="Shard index (0-based)"),
    num_shards: Optional[int] = typer.Option(None, help="Total number of shards"),
    force: bool = typer.Option(False, help="Re-process even if outputs exist"),
    dense: bool = typer.Option(
        False, help="Use dense cylindrical UV extraction (MLP only)"
    ),
    hybrid: bool = typer.Option(
        False,
        help="Use hybrid UV extraction (real pixels in cylindrical UV + MLP fallback)",
    ),
    save_mesh: bool = typer.Option(
        False, help="Save mesh OBJ files (useful for debugging, skipped by default)"
    ),
):
    """Run Fauna inference and UV extraction in a single pass."""
    infer(
        input,
        output,
        checkpoint,
        config,
        uv_size,
        shard,
        num_shards,
        force,
        dense,
        hybrid,
        save_mesh,
    )


@inference_app.command()
def _inference_main(
    input: Path = typer.Option(Path("artifacts/prepared"), help="Input directory"),
    output: Path = typer.Option(
        Path("artifacts/fauna_outputs"), help="Output directory"
    ),
    checkpoint: Optional[Path] = typer.Option(None, help="Fauna checkpoint path"),
    config: Optional[Path] = typer.Option(None, help="Fauna config path"),
):
    """Run Fauna inference on prepared images."""
    inference(input, output, checkpoint, config)


@extract_uv_app.command()
def _extract_uv_main(
    input: Path = typer.Option(Path("artifacts/prepared"), help="Input directory"),
    fauna_outputs: Path = typer.Option(
        Path("artifacts/fauna_outputs"), help="Fauna outputs"
    ),
    output: Path = typer.Option(Path("artifacts/uv_textures"), help="Output directory"),
    checkpoint: Optional[Path] = typer.Option(None, help="Fauna checkpoint path"),
    uv_size: int = typer.Option(512, help="UV texture resolution"),
):
    """Extract UV textures from Fauna outputs."""
    extract_uv(input, fauna_outputs, output, checkpoint, uv_size)


@stitch_app.command()
def _stitch_main(
    input: Path = typer.Option(Path("artifacts/uv_textures"), help="Input directory"),
    output: Path = typer.Option(
        Path("artifacts/composite_textures"), help="Output directory"
    ),
    method: str = typer.Option("weighted_average", help="Blending method"),
):
    """Stitch UV textures for each individual."""
    stitch(input, output, method)


@pipeline_app.command()
def _pipeline_main(
    config: Path = typer.Option(Path("config.yaml"), help="Configuration file"),
):
    """Run full texture stitching pipeline."""
    pipeline(config)


# Entry point functions
def prepare_cli():
    """Entry point for lynx-prepare."""
    prepare_app()


def infer_cli():
    """Entry point for lynx-infer."""
    infer_app()


def inference_cli():
    """Entry point for lynx-inference."""
    inference_app()


def extract_uv_cli():
    """Entry point for lynx-extract-uv."""
    extract_uv_app()


def stitch_cli():
    """Entry point for lynx-stitch."""
    stitch_app()


def pipeline_cli():
    """Entry point for lynx-pipeline."""
    pipeline_app()


# For direct module execution
if __name__ == "__main__":
    app()
