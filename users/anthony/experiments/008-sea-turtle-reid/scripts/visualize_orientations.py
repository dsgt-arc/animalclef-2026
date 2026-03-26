"""Visualize sample images for each orientation label.

Shows a grid: one row per orientation, N sample images per row.
Helps validate whether the labels are consistent and useful for pose estimation.

Run on login node (CPU only, just loads images):
    .venv/bin/python scripts/visualize_orientations.py
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from PIL import Image

TRAIN_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/SeaTurtleID2022/train"
).expanduser()
METADATA = Path("~/scratch/animalclef-2026/data/animal-clef-2026/metadata.csv").expanduser()
OUTPUT = Path("artifacts/exploration/orientation_grid.png")

# Ordered by azimuth arc: left → topleft → top → topright → right, then front/down
ORIENTATIONS = ["left", "topleft", "top", "topright", "right", "front", "down"]
SAMPLES_PER_ROW = 8
CELL_SIZE = 128


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(METADATA)
    turtles = df[(df["dataset"] == "SeaTurtleID2022") & (df["split"] == "train")]

    random.seed(42)

    grid = Image.new(
        "RGB",
        (CELL_SIZE * (SAMPLES_PER_ROW + 1), CELL_SIZE * len(ORIENTATIONS)),
        (30, 30, 30),
    )

    # Add label text via simple positioning
    from PIL import ImageDraw

    draw = ImageDraw.Draw(grid)

    for row, orient in enumerate(ORIENTATIONS):
        subset = turtles[turtles["orientation"] == orient]
        n = len(subset)

        # Draw label
        y_center = row * CELL_SIZE + CELL_SIZE // 2
        draw.text((5, y_center - 8), f"{orient}\n(n={n})", fill="white")

        # Sample images
        samples = subset.sample(n=min(SAMPLES_PER_ROW, n), random_state=42)

        for col, (_, row_data) in enumerate(samples.iterrows()):
            img_path = (
                Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()
                / row_data["path"]
            )
            if not img_path.exists():
                continue

            img = Image.open(img_path).convert("RGB")
            img.thumbnail((CELL_SIZE, CELL_SIZE))

            # Center in cell
            x = (col + 1) * CELL_SIZE + (CELL_SIZE - img.width) // 2
            y = row * CELL_SIZE + (CELL_SIZE - img.height) // 2
            grid.paste(img, (x, y))

    grid.save(OUTPUT)
    print(f"Saved {OUTPUT} ({grid.size[0]}x{grid.size[1]})")

    # Also print stats
    for orient in ORIENTATIONS:
        n = len(turtles[turtles["orientation"] == orient])
        print(f"  {orient:>10s}: {n:>5d} ({100 * n / len(turtles):.1f}%)")
    na = turtles["orientation"].isna().sum()
    if na > 0:
        print(f"  {'(missing)':>10s}: {na:>5d}")


if __name__ == "__main__":
    main()
