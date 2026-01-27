#!/usr/bin/env python
"""Extract surface normals from SealID dataset using Metric3Dv2."""

from pathlib import Path

import numpy as np
import typer
import yaml
from PIL import Image
from tqdm import tqdm
from wildlife_datasets.datasets import SealID

from unwrapping.normals import NormalEstimator, visualize_normals

app = typer.Typer()


@app.command()
def extract(
    config_path: Path = typer.Option(
        Path(__file__).parent.parent / "config.yaml",
        help="Path to config file",
    ),
    data_root: Path | None = typer.Option(
        None,
        help="Override dataset root path",
    ),
    output_dir: Path | None = typer.Option(
        None,
        help="Override output directory",
    ),
    visualize: bool = typer.Option(
        False,
        help="Save normal visualizations",
    ),
    limit: int | None = typer.Option(
        None,
        help="Limit number of images to process",
    ),
):
    """Extract surface normals for all images in SealID dataset."""
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Resolve paths
    dataset_root = Path(data_root or config["dataset"]["root"]).expanduser()
    output_path = Path(output_dir or config["normals"]["output_dir"]).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    canonical_size = tuple(config["normals"]["canonical_size"])

    print(f"Dataset root: {dataset_root}")
    print(f"Output directory: {output_path}")
    print(f"Canonical size: {canonical_size}")

    # Load dataset
    print("Loading SealID dataset...")
    dataset = SealID(str(dataset_root), img_load="full")

    # Initialize estimator
    print("Initializing Metric3Dv2...")
    estimator = NormalEstimator(model_name=config["normals"]["model"])

    # Process images
    indices = range(len(dataset))
    if limit:
        indices = range(min(limit, len(dataset)))

    print(f"Processing {len(indices)} images...")

    for idx in tqdm(indices):
        # Get image info
        row = dataset.df.iloc[idx]
        image_id = row.get("image_id", str(idx))

        # Check if already processed
        normal_path = output_path / f"{image_id}.npy"
        if normal_path.exists():
            continue

        # Load image
        img, _ = dataset[idx]
        if isinstance(img, Image.Image):
            img = np.array(img)

        # Estimate normals
        normals = estimator.estimate(img, canonical_size)

        # Save normals
        np.save(normal_path, normals)

        # Optionally save visualization
        if visualize:
            vis_path = output_path / f"{image_id}_vis.png"
            vis = visualize_normals(normals)
            Image.fromarray(vis).save(vis_path)

    print(f"Done! Normals saved to {output_path}")


@app.command()
def visualize_single(
    image_path: Path = typer.Argument(..., help="Path to input image"),
    output_path: Path = typer.Argument(..., help="Path to save visualization"),
    model_name: str = typer.Option(
        "metric3d_vit_small",
        help="Metric3D model name",
    ),
):
    """Visualize normals for a single image."""
    estimator = NormalEstimator(model_name=model_name)

    img = Image.open(image_path).convert("RGB")
    normals = estimator.estimate(img)

    vis = visualize_normals(normals)
    Image.fromarray(vis).save(output_path)

    print(f"Saved visualization to {output_path}")


if __name__ == "__main__":
    app()
