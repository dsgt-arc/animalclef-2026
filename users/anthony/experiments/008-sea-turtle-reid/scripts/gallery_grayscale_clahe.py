"""Before/after gallery: Original vs Grayscale+CLAHE.

Shows pairs across resolution buckets and orientations.
Left column = original (or SR'd), right column = grayscale+CLAHE.

Usage:
    ~/scratch/animalclef-2026/.venv-turtle-reid/bin/python scripts/gallery_grayscale_clahe.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

EXP_DIR = Path(__file__).parents[1]
DATA_ROOT = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()
SR_DIR = Path("~/scratch/animalclef-2026/artifacts/sr-turtles").expanduser()
OUTPUT_DIR = EXP_DIR / "artifacts/exploration/color-normalization"

DISPLAY_SIZE = 256


def grayscale_clahe(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def load_manifest() -> pd.DataFrame:
    chunks = sorted(SR_DIR.glob("manifest_chunk*.csv"))
    dfs = [pd.read_csv(c) for c in chunks]
    return pd.concat(dfs, ignore_index=True)


def get_best_image(image_id: str, path: str, manifest: pd.DataFrame) -> Path:
    """Return SR path if available, otherwise original."""
    match = manifest[manifest["image_id"] == image_id]
    if len(match) > 0:
        sr_path = Path(match.iloc[0]["sr_path"])
        if sr_path.exists():
            return sr_path
    return DATA_ROOT / path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA_ROOT / "metadata.csv")
    turtles = meta[(meta["dataset"] == "SeaTurtleID2022") & (meta["split"] == "train")].copy()
    manifest = load_manifest()

    # Get sizes for bucketing
    sr_lookup = dict(zip(manifest["image_id"], manifest["original_shorter"]))

    # Sample across orientations and sizes
    # 5 orientations × 4 images each = 20 rows
    orientations = ["left", "right", "topleft", "topright", "top"]
    n_per_orient = 4
    samples = []

    for orient in orientations:
        subset = turtles[turtles["orientation"] == orient]
        picked = subset.sample(n=min(n_per_orient * 5, len(subset)), random_state=42)
        count = 0
        for _, row in picked.iterrows():
            img_path = get_best_image(row["image_id"], row["path"], manifest)
            if img_path.exists():
                orig_shorter = sr_lookup.get(row["image_id"], None)
                if orig_shorter is None:
                    img = Image.open(DATA_ROOT / row["path"])
                    orig_shorter = min(img.size)
                samples.append(
                    {
                        "image_id": row["image_id"],
                        "orientation": orient,
                        "path": str(img_path),
                        "original_shorter": orig_shorter,
                    }
                )
                count += 1
                if count >= n_per_orient:
                    break

    n_rows = len(samples)
    print(f"Selected {n_rows} images")

    fig, axes = plt.subplots(n_rows, 2, figsize=(8, 3 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle("Original vs Grayscale + CLAHE", fontsize=14, y=1.005)
    axes[0, 0].set_title("Original / SR", fontsize=11, fontweight="bold")
    axes[0, 1].set_title("Grayscale + CLAHE", fontsize=11, fontweight="bold")

    for i, s in enumerate(samples):
        img = np.array(
            Image.open(s["path"]).convert("RGB").resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)
        )
        enhanced = grayscale_clahe(img)

        axes[i, 0].imshow(img)
        axes[i, 0].axis("off")
        axes[i, 0].set_ylabel(
            f"{s['orientation']}\n{int(s['original_shorter'])}px",
            fontsize=9,
            rotation=0,
            labelpad=50,
            va="center",
        )

        axes[i, 1].imshow(enhanced)
        axes[i, 1].axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "grayscale_clahe_gallery.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
