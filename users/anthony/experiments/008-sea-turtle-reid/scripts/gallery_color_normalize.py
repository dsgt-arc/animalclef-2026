"""Compare color normalization approaches on SR'd turtle images.

Shows: Original | Grayscale | CLAHE | Gray-world white balance | Edge map
Same images as the SR before/after gallery for direct comparison.

Usage:
    .venv/bin/python scripts/gallery_color_normalize.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

EXP_DIR = Path(__file__).parents[1]
SR_DIR = Path("~/scratch/animalclef-2026/artifacts/sr-turtles").expanduser()
OUTPUT_DIR = EXP_DIR / "artifacts/exploration"

DISPLAY_SIZE = 256

BUCKETS = [
    ("< 32px", 0, 32),
    ("32-64px", 32, 64),
    ("64-128px", 64, 128),
    ("128-256px", 128, 256),
]

SAMPLES_PER_BUCKET = 1


def load_manifest() -> pd.DataFrame:
    chunks = sorted(SR_DIR.glob("manifest_chunk*.csv"))
    dfs = [pd.read_csv(c) for c in chunks]
    return pd.concat(dfs, ignore_index=True)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert to grayscale, return as 3-channel for display."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """CLAHE on L channel in LAB space."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gray_world_wb(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: shift each channel so mean = 128."""
    result = img.astype(np.float32)
    for c in range(3):
        mean = result[:, :, c].mean()
        if mean > 0:
            result[:, :, c] = result[:, :, c] * (128.0 / mean)
    return np.clip(result, 0, 255).astype(np.uint8)


def edge_map(img: np.ndarray) -> np.ndarray:
    """Canny edge detection, return as 3-channel."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def grayscale_clahe(img: np.ndarray) -> np.ndarray:
    """Grayscale + CLAHE for maximum scute contrast without color."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


METHODS = [
    ("Original", lambda x: x),
    ("Grayscale", to_grayscale),
    ("Gray + CLAHE", grayscale_clahe),
    ("CLAHE (color)", apply_clahe),
    ("Gray-world WB", gray_world_wb),
    ("Edges (Canny)", edge_map),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    # Select same stratified samples
    samples = []
    for label, lo, hi in BUCKETS:
        bucket = manifest[
            (manifest["original_shorter"] >= lo) & (manifest["original_shorter"] < hi)
        ]
        if len(bucket) == 0:
            continue
        n = min(SAMPLES_PER_BUCKET, len(bucket))
        sampled = bucket.sample(n=n, random_state=42)
        for _, row in sampled.iterrows():
            samples.append({**row.to_dict(), "bucket": label})

    n_rows = len(samples)
    n_cols = len(METHODS)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(
        "Color Normalization Comparison — SR'd Turtle Images",
        fontsize=14,
        y=1.01,
    )

    # Column headers
    for j, (name, _) in enumerate(METHODS):
        axes[0, j].set_title(name, fontsize=10, fontweight="bold")

    for i, s in enumerate(samples):
        sr_path = Path(s["sr_path"])
        if not sr_path.exists():
            for j in range(n_cols):
                axes[i, j].text(0.5, 0.5, "missing", ha="center", va="center")
                axes[i, j].axis("off")
            continue

        img = np.array(
            Image.open(sr_path).convert("RGB").resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)
        )

        for j, (name, fn) in enumerate(METHODS):
            result = fn(img)
            axes[i, j].imshow(result)
            axes[i, j].axis("off")

            if j == 0:
                orig_size = f"{int(s['original_shorter'])}px"
                axes[i, j].set_ylabel(
                    f"{s['bucket']}\n({orig_size})",
                    fontsize=8,
                    rotation=0,
                    labelpad=60,
                    va="center",
                )

    plt.tight_layout()
    out_path = OUTPUT_DIR / "color-normalization" / "color_normalization_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
