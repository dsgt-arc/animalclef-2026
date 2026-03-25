"""Explore SeaTurtleID2022 image dimensions and identity distribution.

Run in salloc (needs filesystem access, no GPU):
    salloc --mem=8G --time=00:15:00 -q inferno --account=paceship-dsgt_clef2026 \
        -- bash -c 'cd <exp_root> && .venv/bin/python scripts/explore_data.py'
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

TRAIN_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/SeaTurtleID2022/train"
).expanduser()
TEST_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/SeaTurtleID2022/test"
).expanduser()
OUTPUT_DIR = Path("artifacts/exploration")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Train images (organized by identity folder) ---
    print("=== TRAIN SET ===")
    identity_dirs = sorted([d for d in TRAIN_DIR.iterdir() if d.is_dir()])
    print(f"Identities: {len(identity_dirs)}")

    widths, heights, min_dims = [], [], []
    imgs_per_id = []
    all_paths = []

    for id_dir in identity_dirs:
        imgs = list(id_dir.glob("*.JPG")) + list(id_dir.glob("*.jpg"))
        imgs_per_id.append(len(imgs))
        for img_path in imgs:
            all_paths.append(img_path)
            img = Image.open(img_path)
            w, h = img.size
            widths.append(w)
            heights.append(h)
            min_dims.append(min(w, h))

    widths = np.array(widths)
    heights = np.array(heights)
    min_dims = np.array(min_dims)
    imgs_per_id = np.array(imgs_per_id)

    print(f"Total images: {len(widths)}")
    print(
        f"\nWidth:  min={widths.min()} p25={np.percentile(widths, 25):.0f} "
        f"median={np.median(widths):.0f} p75={np.percentile(widths, 75):.0f} max={widths.max()}"
    )
    print(
        f"Height: min={heights.min()} p25={np.percentile(heights, 25):.0f} "
        f"median={np.median(heights):.0f} p75={np.percentile(heights, 75):.0f} max={heights.max()}"
    )
    print(
        f"Min(w,h): min={min_dims.min()} p25={np.percentile(min_dims, 25):.0f} "
        f"median={np.median(min_dims):.0f} p75={np.percentile(min_dims, 75):.0f} max={min_dims.max()}"
    )

    for thresh in [64, 128, 256, 512]:
        n = (min_dims >= thresh).sum()
        print(f"  min(w,h) >= {thresh}px: {n}/{len(min_dims)} ({100 * n / len(min_dims):.1f}%)")

    print("\nImages per identity:")
    print(
        f"  min={imgs_per_id.min()} p25={np.percentile(imgs_per_id, 25):.0f} "
        f"median={np.median(imgs_per_id):.0f} p75={np.percentile(imgs_per_id, 75):.0f} "
        f"max={imgs_per_id.max()}"
    )
    print(f"  Identities with >=5 images: {(imgs_per_id >= 5).sum()}")
    print(f"  Identities with >=10 images: {(imgs_per_id >= 10).sum()}")

    # --- Test images (flat directory) ---
    print("\n=== TEST SET ===")
    test_imgs = list(TEST_DIR.glob("*.JPG")) + list(TEST_DIR.glob("*.jpg"))
    print(f"Total images: {len(test_imgs)}")
    test_widths, test_heights = [], []
    for img_path in test_imgs:
        img = Image.open(img_path)
        w, h = img.size
        test_widths.append(w)
        test_heights.append(h)
    test_min = np.minimum(test_widths, test_heights)
    print(f"Min(w,h): min={test_min.min()} median={np.median(test_min):.0f} max={test_min.max()}")

    # --- Sample grid: 10 images across the size distribution ---
    print("\n=== SAVING SAMPLE GRID ===")
    sorted_idx = np.argsort(min_dims)
    sample_idx = [sorted_idx[int(len(sorted_idx) * (i + 0.5) / 10)] for i in range(10)]

    grid_size = 256
    grid = Image.new("RGB", (grid_size * 5, grid_size * 2))
    for i, idx in enumerate(sample_idx):
        img = Image.open(all_paths[idx]).convert("RGB")
        # Resize preserving aspect ratio, fit in grid_size x grid_size
        img.thumbnail((grid_size, grid_size))
        # Center on grid cell
        x = (i % 5) * grid_size + (grid_size - img.width) // 2
        y = (i // 5) * grid_size + (grid_size - img.height) // 2
        grid.paste(img, (x, y))

    grid_path = OUTPUT_DIR / "sample_grid.png"
    grid.save(grid_path)
    print(f"Saved {grid_path}")
    for i, idx in enumerate(sample_idx):
        print(f"  [{i}] {all_paths[idx].name}: {widths[idx]}x{heights[idx]}")


if __name__ == "__main__":
    main()
