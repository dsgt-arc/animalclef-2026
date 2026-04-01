"""Export enhanced dataset for Label Studio with pre-annotated masks.

Generates:
1. Images directory with enhanced grayscale PNGs
2. JSON import file with RLE-encoded mask pre-annotations
3. Tarball of everything for easy transfer

Label Studio brush masks use a custom RLE format on a flattened RGBA array.

Usage:
    python scripts/export_label_studio.py
    # or to only export outliers:
    python scripts/export_label_studio.py --outliers-only
"""

from __future__ import annotations

import base64
import json
import tarfile
from pathlib import Path

import numpy as np
import typer
from PIL import Image
from tqdm import tqdm

app = typer.Typer()

ENHANCED_DIR = Path("~/scratch/animalclef-2026/artifacts/turtle-enhanced-512").expanduser()


def mask_to_rle(mask: np.ndarray) -> list[int]:
    """Convert binary mask to Label Studio brush RLE format.

    Label Studio expects RLE on a flattened array of length H*W*4 (RGBA).
    The mask channel is the 4th (alpha) channel. We encode runs of the
    alpha channel: 0 = transparent (background), 255 = opaque (foreground).
    """
    h, w = mask.shape
    # Create RGBA flat array: for brush masks, we only care about the alpha channel
    # But the RLE encodes ALL 4 channels flattened: [R0,G0,B0,A0, R1,G1,B1,A1, ...]
    # For a green brush: FG pixels = (0,255,0,255), BG pixels = (0,0,0,0)
    flat = np.zeros(h * w * 4, dtype=np.uint8)
    mask_flat = mask.flatten() > 127
    for i in range(h * w):
        if mask_flat[i]:
            idx = i * 4
            flat[idx + 1] = 255  # G
            flat[idx + 3] = 255  # A

    # RLE encode
    rle = []
    prev = flat[0]
    count = 1
    for val in flat[1:]:
        if val == prev:
            count += 1
        else:
            rle.append(count)
            prev = val
            count = 1
    rle.append(count)
    return rle


def mask_to_b64png(mask: np.ndarray) -> str:
    """Convert binary mask to base64-encoded PNG for Label Studio."""
    # Create RGBA image: green where mask is positive
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    fg = mask > 127
    rgba[fg, 1] = 255  # Green
    rgba[fg, 3] = 255  # Alpha

    img = Image.fromarray(rgba, "RGBA")
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.command()
def main(
    enhanced_dir: Path = typer.Option(ENHANCED_DIR, help="Enhanced dataset directory"),
    output_dir: Path = typer.Option(
        Path("label-studio/export"), help="Output directory for Label Studio data"
    ),
    display_size: int = typer.Option(128, help="Resize images to this size for labeling"),
    outliers_only: bool = typer.Option(
        False, help="Only export outlier masks (<20%% or >95%% coverage)"
    ),
    coverage_lo: float = typer.Option(20.0, help="Low coverage threshold (%)"),
    coverage_hi: float = typer.Option(95.0, help="High coverage threshold (%)"),
):
    """Export enhanced images + pre-annotated masks for Label Studio."""
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Find all samples
    mask_paths = sorted(enhanced_dir.glob("**/mask.png"))
    print(f"Found {len(mask_paths)} samples")

    tasks = []
    skipped = 0

    for mask_path in tqdm(mask_paths, desc="Exporting"):
        sample_dir = mask_path.parent
        rgb_path = sample_dir / "rgb.png"
        if not rgb_path.exists():
            continue

        # Compute coverage for filtering
        mask_arr = np.array(Image.open(mask_path))
        coverage = (mask_arr > 127).sum() / mask_arr.size * 100

        if outliers_only and coverage_lo <= coverage <= coverage_hi:
            skipped += 1
            continue

        # Build stable image ID
        image_id = str(sample_dir.relative_to(enhanced_dir)).replace("/", "_")

        # Resize image for labeling and save to export dir
        dest = images_dir / f"{image_id}.png"
        if not dest.exists():
            img = Image.open(rgb_path)
            if display_size and display_size != img.size[0]:
                img = img.resize((display_size, display_size), Image.LANCZOS)
            img.save(dest)

        # Resize mask to match display size
        if display_size and display_size != mask_arr.shape[0]:
            mask_resized = np.array(
                Image.fromarray(mask_arr).resize((display_size, display_size), Image.NEAREST)
            )
        else:
            mask_resized = mask_arr

        # Pre-annotation: base64 PNG mask (small binary mask)
        mask_b64 = mask_to_b64png(mask_resized)

        h, w = mask_resized.shape
        task = {
            "data": {
                "image": f"/data/local-files/?d=images/{image_id}.png",
            },
            "meta": {
                "image_id": image_id,
                "coverage": round(coverage, 1),
            },
            "predictions": [
                {
                    "model_version": "variance_convex_hull_v1",
                    "result": [
                        {
                            "from_name": "mask",
                            "to_name": "image",
                            "type": "brushlabels",
                            "value": {
                                "format": "png",
                                "png": mask_b64,
                                "brushlabels": ["turtle"],
                            },
                            "original_width": w,
                            "original_height": h,
                        }
                    ],
                }
            ],
        }
        tasks.append(task)

    print(f"\nExported {len(tasks)} tasks (skipped {skipped} within normal range)")

    # Compute z-scores and sort by |z-score| descending (worst outliers first)
    coverages = np.array([t["meta"]["coverage"] for t in tasks])
    mean_cov = coverages.mean()
    std_cov = coverages.std()
    if std_cov > 0:
        zscores = (coverages - mean_cov) / std_cov
    else:
        zscores = np.zeros_like(coverages)

    for i, t in enumerate(tasks):
        t["meta"]["zscore"] = round(float(zscores[i]), 2)

    # Sort by |z-score| descending — most anomalous masks first
    tasks.sort(key=lambda t: abs(t["meta"]["zscore"]), reverse=True)

    print(f"Coverage: mean={mean_cov:.1f}%, std={std_cov:.1f}%")
    print(f"Top outliers: {[t['meta']['coverage'] for t in tasks[:5]]}")

    # Save JSON
    json_path = output_dir / "tasks.json"
    with open(json_path, "w") as f:
        json.dump(tasks, f, indent=2)
    print(f"Saved: {json_path}")

    # Create tarball
    tarball_path = output_dir.parent / "label-studio-export.tar.gz"
    print(f"Creating tarball: {tarball_path}")
    with tarfile.open(tarball_path, "w:gz") as tar:
        tar.add(json_path, arcname="tasks.json")
        # Add images
        for img_path in tqdm(
            sorted(images_dir.glob("*.png")),
            desc="Packing images",
        ):
            tar.add(img_path, arcname=f"images/{img_path.name}")

    import os

    size_mb = os.path.getsize(tarball_path) / 1e6
    print(f"Tarball: {tarball_path} ({size_mb:.0f} MB)")
    print("\nDone! Transfer tarball to local machine and run setup_label_studio.sh")


if __name__ == "__main__":
    app()
