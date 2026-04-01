"""Tune local variance segmentation parameters for turtle head outline.

Sweeps window size and morphological cleanup, all with convex hull.

Usage:
    sbatch jobs/run-script-cpu.sbatch scripts/gallery_variance_tuning.py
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
PADDED_DATA = EXP_DIR / "artifacts/magicpony-data-padded/train"
OUTPUT_DIR = EXP_DIR / "artifacts/exploration/color-normalization"

DISPLAY_SIZE = 256


def enhance(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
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
    win: int = 15,
    morph_size: int = 7,
    close_iter: int = 3,
    open_iter: int = 2,
    pre_blur: int = 0,
    convex: bool = True,
) -> np.ndarray:
    """Local variance segmentation with tunable parameters."""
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
    if close_iter > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    if open_iter > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)

    # Keep largest contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        filled = np.zeros_like(mask)
        if convex:
            hull = cv2.convexHull(largest)
            cv2.drawContours(filled, [hull], -1, 255, -1)
        else:
            cv2.drawContours(filled, [largest], -1, 255, -1)
        mask = filled

    return mask


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.3) -> np.ndarray:
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    overlay = img.copy()
    mask_bool = mask > 127
    overlay[mask_bool] = (
        overlay[mask_bool].astype(np.float32) * (1 - alpha)
        + np.array(color, dtype=np.float32) * alpha
    ).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 2)
    return overlay


def load_manifest() -> pd.DataFrame:
    chunks = sorted(SR_DIR.glob("manifest_chunk*.csv"))
    dfs = [pd.read_csv(c) for c in chunks]
    return pd.concat(dfs, ignore_index=True)


def get_best_image(image_id, path: str, manifest: pd.DataFrame) -> Path:
    match = manifest[manifest["image_id"] == image_id]
    if len(match) > 0:
        sr_path = Path(match.iloc[0]["sr_path"])
        if sr_path.exists():
            return sr_path
    return DATA_ROOT / path


def load_sam_mask(path: str) -> np.ndarray | None:
    p = Path(path)
    sname = f"{p.parent.name}_{p.stem}"
    mask_path = PADDED_DATA / sname / "mask.png"
    if mask_path.exists():
        return np.array(Image.open(mask_path).convert("L"))
    return None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA_ROOT / "metadata.csv")
    turtles = meta[(meta["dataset"] == "SeaTurtleID2022") & (meta["split"] == "train")].copy()
    manifest = load_manifest()

    # Select diverse samples with SAM masks
    orientations = ["left", "right", "topleft", "topright", "top"]
    samples = []
    for orient in orientations:
        subset = turtles[turtles["orientation"] == orient]
        picked = subset.sample(n=min(30, len(subset)), random_state=42)
        count = 0
        for _, row in picked.iterrows():
            sam_mask = load_sam_mask(row["path"])
            if sam_mask is None:
                continue
            img_path = get_best_image(row["image_id"], row["path"], manifest)
            if not img_path.exists():
                continue
            samples.append(
                {
                    "orientation": orient,
                    "img_path": str(img_path),
                    "meta_path": row["path"],
                }
            )
            count += 1
            if count >= 2:
                break

    print(f"Selected {len(samples)} images")

    # Parameter configurations to sweep
    configs = [
        {
            "label": "win=11\nmorph=5\nclose=2",
            "win": 11,
            "morph_size": 5,
            "close_iter": 2,
            "open_iter": 1,
            "pre_blur": 0,
        },
        {
            "label": "win=15\nmorph=7\nclose=3",
            "win": 15,
            "morph_size": 7,
            "close_iter": 3,
            "open_iter": 2,
            "pre_blur": 0,
        },
        {
            "label": "win=21\nmorph=9\nclose=4",
            "win": 21,
            "morph_size": 9,
            "close_iter": 4,
            "open_iter": 2,
            "pre_blur": 0,
        },
        {
            "label": "win=31\nmorph=11\nclose=5",
            "win": 31,
            "morph_size": 11,
            "close_iter": 5,
            "open_iter": 2,
            "pre_blur": 0,
        },
        {
            "label": "win=21\nblur=3\nmorph=9",
            "win": 21,
            "morph_size": 9,
            "close_iter": 4,
            "open_iter": 2,
            "pre_blur": 3,
        },
        {
            "label": "win=31\nblur=3\nmorph=11",
            "win": 31,
            "morph_size": 11,
            "close_iter": 5,
            "open_iter": 2,
            "pre_blur": 3,
        },
    ]

    n_rows = len(samples)
    # columns: enhanced | config1..N | SAM ref
    n_cols = 2 + len(configs)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.8 * n_cols, 2.8 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle("Local Variance + Convex Hull: Parameter Sweep", fontsize=13, y=1.005)

    # Headers
    axes[0, 0].set_title("Enhanced", fontsize=8, fontweight="bold")
    for j, cfg in enumerate(configs):
        axes[0, j + 1].set_title(cfg["label"], fontsize=7, fontweight="bold")
    axes[0, -1].set_title("SAM\n(reference)", fontsize=8, fontweight="bold")

    for i, s in enumerate(samples):
        img_rgb = np.array(
            Image.open(s["img_path"])
            .convert("RGB")
            .resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)
        )
        gray_enhanced = enhance(img_rgb)
        sam_mask = load_sam_mask(s["meta_path"])
        sam_mask = np.array(
            Image.fromarray(sam_mask).resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.NEAREST)
        )

        # Enhanced image
        axes[i, 0].imshow(gray_enhanced, cmap="gray")
        axes[i, 0].axis("off")
        axes[i, 0].set_ylabel(s["orientation"], fontsize=9, rotation=0, labelpad=40, va="center")

        # Each config
        for j, cfg in enumerate(configs):
            mask = variance_mask(
                gray_enhanced,
                win=cfg["win"],
                morph_size=cfg["morph_size"],
                close_iter=cfg["close_iter"],
                open_iter=cfg["open_iter"],
                pre_blur=cfg["pre_blur"],
                convex=True,
            )
            overlay = overlay_mask(gray_enhanced, mask)
            axes[i, j + 1].imshow(overlay)
            axes[i, j + 1].axis("off")

            # IoU with SAM
            intersection = ((mask > 127) & (sam_mask > 127)).sum()
            union = ((mask > 127) | (sam_mask > 127)).sum()
            iou = intersection / max(union, 1)
            axes[i, j + 1].set_xlabel(f"IoU: {iou:.2f}", fontsize=7)

        # SAM reference
        overlay_sam = overlay_mask(gray_enhanced, sam_mask)
        axes[i, -1].imshow(overlay_sam)
        axes[i, -1].axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "variance_tuning_gallery.png"
    fig.savefig(out_path, dpi=100, bbox_inches="tight")

    import os

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"Saved: {out_path}")
    print(f"Size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
