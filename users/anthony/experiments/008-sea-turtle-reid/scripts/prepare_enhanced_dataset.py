"""Generate enhanced turtle dataset: grayscale + hist stretch + unsharp + variance mask.

For each turtle image:
1. Load SR'd image (if available) or original
2. Resize to 512x512
3. Convert to grayscale + hist stretch + unsharp
4. Generate binary mask via local variance + convex hull (win=31, morph=11, blur=3)
5. Save as: {output_dir}/{split}/{identity}/{stem}/rgb.png + mask.png

Usage:
    sbatch jobs/run-prepare-enhanced.sbatch
    # or with array job:
    sbatch jobs/run-prepare-enhanced.sbatch --chunk 0 --num-chunks 8
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import typer
from PIL import Image
from tqdm import tqdm

app = typer.Typer()

TARGET_SIZE = 512


def enhance(img_rgb: np.ndarray) -> np.ndarray:
    """Grayscale + histogram stretch + unsharp masking."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo = np.percentile(gray, 1)
    hi = np.percentile(gray, 99)
    if hi > lo:
        gray = (gray - lo) / (hi - lo) * 255
    gray = np.clip(gray, 0, 255)
    blur = cv2.GaussianBlur(gray, (0, 0), 5)
    sharp = gray + 1.5 * (gray - blur)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def variance_mask(
    gray: np.ndarray,
    win: int = 31,
    morph_size: int = 11,
    close_iter: int = 5,
    open_iter: int = 2,
    pre_blur: float = 3,
) -> np.ndarray:
    """Local variance + convex hull segmentation."""
    g = gray.astype(np.float32)
    if pre_blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), pre_blur)

    mean = cv2.blur(g, (win, win))
    mean_sq = cv2.blur(g**2, (win, win))
    var = np.clip(mean_sq - mean**2, 0, None)

    var_norm = np.sqrt(var)
    mx = var_norm.max()
    if mx > 0:
        var_norm = var_norm / mx * 255
    var_u8 = var_norm.astype(np.uint8)

    _, mask = cv2.threshold(var_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)

    # Largest contour + convex hull
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(largest)
        cv2.drawContours(result, [hull], -1, 255, -1)

    return result


def load_sr_manifest(sr_dir: Path) -> dict:
    """Load SR manifest chunks into a lookup by image_id."""
    chunks = sorted(sr_dir.glob("manifest_chunk*.csv"))
    if not chunks:
        return {}
    dfs = [pd.read_csv(c) for c in chunks]
    manifest = pd.concat(dfs, ignore_index=True)
    return dict(zip(manifest["image_id"], manifest["sr_path"]))


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser(),
        help="Path to animal-clef-2026 data root",
    ),
    sr_dir: Path = typer.Option(
        Path("~/scratch/animalclef-2026/artifacts/sr-turtles").expanduser(),
        help="Directory with SR images and manifests",
    ),
    output_dir: Path = typer.Option(
        Path("~/scratch/animalclef-2026/artifacts/turtle-enhanced-512").expanduser(),
        help="Output directory for enhanced dataset",
    ),
    target_size: int = typer.Option(TARGET_SIZE, help="Output image size"),
    chunk: int = typer.Option(0, help="Array task index (0-based)"),
    num_chunks: int = typer.Option(1, help="Total number of array tasks"),
):
    """Generate enhanced grayscale + mask dataset for all turtle images."""
    meta = pd.read_csv(data_root / "metadata.csv")
    turtles = meta[meta["dataset"] == "SeaTurtleID2022"].copy()
    turtles = turtles.sort_values("image_id").reset_index(drop=True)

    print(f"Total turtle images: {len(turtles)}")

    # Load SR manifest
    sr_lookup = load_sr_manifest(sr_dir)
    print(f"SR images available: {len(sr_lookup)}")

    # Partition for array jobs
    chunk_size = (len(turtles) + num_chunks - 1) // num_chunks
    start = chunk * chunk_size
    end = min(start + chunk_size, len(turtles))
    chunk_df = turtles.iloc[start:end]

    print(f"Chunk {chunk}/{num_chunks}: images {start}-{end} ({len(chunk_df)} images)")

    if len(chunk_df) == 0:
        print("Nothing to process.")
        return

    output_dir = Path(output_dir)
    stats = {"total": 0, "sr_used": 0, "original_used": 0, "errors": 0}

    for _, row in tqdm(chunk_df.iterrows(), total=len(chunk_df), desc=f"chunk {chunk}"):
        try:
            # Pick best source: SR if available, otherwise original
            sr_path = sr_lookup.get(row["image_id"])
            if sr_path and Path(sr_path).exists():
                img = Image.open(sr_path).convert("RGB")
                stats["sr_used"] += 1
            else:
                img = Image.open(data_root / row["path"]).convert("RGB")
                stats["original_used"] += 1

            # Resize to target
            img_resized = img.resize((target_size, target_size), Image.LANCZOS)
            img_np = np.array(img_resized)

            # Enhance
            gray_enhanced = enhance(img_np)

            # Generate mask
            mask = variance_mask(gray_enhanced)

            # Output path: split/identity/stem/
            rel = Path(row["path"])
            parts = rel.parts
            sea_idx = next(i for i, p in enumerate(parts) if p == "SeaTurtleID2022")
            # train/identity/filename or test/filename
            sub_parts = parts[sea_idx + 1 :]
            stem = Path(sub_parts[-1]).stem
            sample_dir = output_dir / Path(*sub_parts[:-1]) / stem
            sample_dir.mkdir(parents=True, exist_ok=True)

            # Save grayscale enhanced as 3-channel PNG (for model compatibility)
            gray_rgb = cv2.cvtColor(gray_enhanced, cv2.COLOR_GRAY2RGB)
            Image.fromarray(gray_rgb).save(sample_dir / "rgb.png")
            Image.fromarray(mask).save(sample_dir / "mask.png")

            stats["total"] += 1

        except Exception as e:
            print(f"  Error: {row['image_id']}: {e}")
            stats["errors"] += 1

    # Save chunk stats
    print(f"\nDone: {stats['total']} images processed")
    print(f"  SR used: {stats['sr_used']}, original used: {stats['original_used']}")
    print(f"  Errors: {stats['errors']}")

    stats_path = output_dir / f"stats_chunk{chunk:02d}.json"
    import json

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    app()
