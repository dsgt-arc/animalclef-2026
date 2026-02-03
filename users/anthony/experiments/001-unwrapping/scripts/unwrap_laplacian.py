#!/usr/bin/env python
"""Unwrap textures using Laplacian-based UV mapping (CPU-only, deterministic)."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import typer
import yaml
from PIL import Image
from tqdm import tqdm
from wildlife_datasets.datasets import SealIDSegmented

from unwrapping.laplacian_uv import compute_uv_coords
from unwrapping.normals import load_normals
from unwrapping.unwrap import unwrap_texture

app = typer.Typer()


def process_single_image(
    image_id: str,
    image_path: Path,
    normals_path: Path,
    tex_path: Path,
    subsample: int,
    clamp_min: float,
    output_size: tuple[int, int],
    uv_path: Path | None = None,
) -> dict | None:
    """Process a single image: load, compute UV, unwrap, and save texture.

    Returns a result dict on success, or None if skipped/failed.
    """
    tex_file = tex_path / f"{image_id}.png"
    uv_file = uv_path / f"{image_id}.npy" if uv_path else None

    # Skip if all outputs already exist
    tex_exists = tex_file.exists()
    uv_exists = uv_file.exists() if uv_file else True
    if tex_exists and uv_exists:
        return None  # already done

    normal_file = normals_path / f"{image_id}.npy"
    if not normal_file.exists():
        return None

    img = np.array(Image.open(image_path).convert("RGB"))
    mask = img.sum(axis=-1) > 0
    normals = load_normals(normal_file)

    uv_coords = compute_uv_coords(
        mask, normals, subsample=subsample, clamp_min=clamp_min
    )

    # Save raw UV coordinates for downstream use (e.g. MLP proxy target)
    if uv_file and not uv_exists:
        np.save(uv_file, uv_coords.astype(np.float32))

    if not tex_exists:
        texture = unwrap_texture(img, uv_coords, mask, output_size)
        Image.fromarray(texture).save(tex_file)

    return {"image_id": image_id}


@app.command()
def unwrap(
    config_path: Path = typer.Option(
        Path(__file__).parent.parent / "config.yaml",
        help="Path to config file",
    ),
    data_root: Path | None = typer.Option(None, help="Override dataset root path"),
    normals_dir: Path | None = typer.Option(None, help="Override normals directory"),
    texture_dir: Path | None = typer.Option(
        None, help="Override texture output directory"
    ),
    limit: int | None = typer.Option(None, help="Limit number of images to process"),
    verbose: bool = typer.Option(False, help="Print progress details"),
    shard_index: int = typer.Option(0, help="Shard index for distributed processing"),
    num_shards: int = typer.Option(1, help="Total number of shards"),
    workers: int = typer.Option(1, help="Number of parallel workers"),
):
    """Batch-unwrap all images using Laplacian UV mapping."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset_root = Path(data_root or config["dataset"]["root"]).expanduser()
    normals_path = Path(normals_dir or config["normals"]["output_dir"]).expanduser()

    lap_config = config.get("laplacian", {})
    tex_path = Path(
        texture_dir or lap_config.get("output_dir", config["unwrap"]["output_dir"])
    ).expanduser()
    uv_path = (
        Path(lap_config["uv_dir"]).expanduser() if "uv_dir" in lap_config else None
    )
    subsample = lap_config.get("subsample", 1)
    clamp_min = lap_config.get("clamp_min", 1e-6)
    output_size = tuple(config["unwrap"]["output_size"])

    tex_path.mkdir(parents=True, exist_ok=True)
    if uv_path:
        uv_path.mkdir(parents=True, exist_ok=True)

    segmented_root = Path(
        config["dataset"].get("segmented_root", str(dataset_root) + "Segmented")
    ).expanduser()

    print(f"Dataset root: {dataset_root}")
    print(f"Segmented root: {segmented_root}")
    print(f"Normals directory: {normals_path}")
    print(f"Texture output: {tex_path}")
    if uv_path:
        print(f"UV coords output: {uv_path}")
    print(f"Subsample: {subsample}, clamp_min: {clamp_min}")
    print(f"Shard: {shard_index}/{num_shards}, workers: {workers}")

    print("Loading SealIDSegmented dataset...")
    dataset = SealIDSegmented(str(segmented_root), img_load="full")

    # Build list of (image_id, image_path) pairs
    all_indices = list(range(len(dataset)))
    if limit:
        all_indices = all_indices[: min(limit, len(dataset))]

    # Interleaved sharding for even distribution of variable-cost images
    shard_indices = all_indices[shard_index::num_shards]

    image_tasks = []
    for idx in shard_indices:
        row = dataset.df.iloc[idx]
        image_id = row.get("image_id", str(idx))
        image_path = segmented_root / row["path"]
        image_tasks.append((image_id, image_path))

    print(
        f"Processing {len(image_tasks)} images (shard {shard_index} of {num_shards})..."
    )

    results = []
    skipped = 0

    if workers <= 1:
        # Single-threaded path
        for image_id, image_path in tqdm(image_tasks):
            result = process_single_image(
                image_id,
                image_path,
                normals_path,
                tex_path,
                subsample,
                clamp_min,
                output_size,
                uv_path=uv_path,
            )
            if result is None:
                skipped += 1
            else:
                results.append(result)
                if verbose:
                    print(f"  {image_id}: texture saved")
    else:
        # Multiprocessing path
        futures = {}
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for image_id, image_path in image_tasks:
                future = executor.submit(
                    process_single_image,
                    image_id,
                    image_path,
                    normals_path,
                    tex_path,
                    subsample,
                    clamp_min,
                    output_size,
                    uv_path,
                )
                futures[future] = image_id

            for future in tqdm(as_completed(futures), total=len(futures)):
                image_id = futures[future]
                try:
                    result = future.result()
                    if result is None:
                        skipped += 1
                    else:
                        results.append(result)
                        if verbose:
                            print(f"  {image_id}: texture saved")
                except Exception as exc:
                    print(f"  {image_id}: FAILED ({exc})")

    print(
        f"Done! {len(results)} processed, "
        f"{skipped} skipped (already exist/missing normals)."
    )
    print(f"Textures saved to {tex_path}")

    # Skip summary for sharded runs (incomplete data)
    if num_shards > 1:
        return

    summary = {
        "method": "laplacian",
        "subsample": subsample,
        "clamp_min": clamp_min,
        "processed": len(results),
        "skipped_existing": skipped,
        "total": len(image_tasks),
        "images": results,
    }
    summary_file = tex_path / "summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)


@app.command()
def unwrap_single(
    image_path: Path = typer.Argument(..., help="Path to input image"),
    normals_path: Path = typer.Argument(..., help="Path to normals .npy file"),
    output_path: Path = typer.Argument(..., help="Path to save unwrapped texture"),
    uv_output: Path | None = typer.Option(None, help="Path to save UV coords (.npy)"),
    subsample: int = typer.Option(1, help="Vertex subsampling factor"),
    clamp_min: float = typer.Option(1e-6, help="Minimum cotangent weight"),
    output_size: int = typer.Option(256, help="Output texture size (square)"),
):
    """Unwrap a single image using Laplacian UV mapping."""
    img = np.array(Image.open(image_path).convert("RGB"))
    mask = img.sum(axis=-1) > 0
    normals = load_normals(normals_path)

    print(f"Image: {img.shape}, foreground pixels: {mask.sum()}")

    uv_coords = compute_uv_coords(
        mask, normals, subsample=subsample, clamp_min=clamp_min
    )

    if uv_output:
        uv_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(uv_output, uv_coords.astype(np.float32))
        print(f"Saved UV coords to {uv_output}")

    texture = unwrap_texture(img, uv_coords, mask, (output_size, output_size))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(texture).save(output_path)
    print(f"Saved unwrapped texture to {output_path}")


if __name__ == "__main__":
    app()
