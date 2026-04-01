"""Compare binary segmentation methods on enhanced grayscale turtle images.

Shows: Enhanced | Otsu | Adaptive thresh | GrabCut | Local variance | SAM (reference)

Usage:
    ~/scratch/animalclef-2026/.venv-turtle-reid/bin/python scripts/gallery_segmentation.py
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
    """Grayscale + hist stretch + unsharp."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo = np.percentile(gray, 1)
    hi = np.percentile(gray, 99)
    if hi > lo:
        gray = (gray - lo) / (hi - lo) * 255
    gray = np.clip(gray, 0, 255)
    blur = cv2.GaussianBlur(gray, (0, 0), 5)
    sharp = gray + 1.5 * (gray - blur)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def seg_otsu(gray: np.ndarray) -> np.ndarray:
    """Otsu's automatic thresholding."""
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Pick whichever label covers the center (turtle should be centered)
    h, w = mask.shape
    center_val = mask[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3].mean()
    if center_val < 128:
        mask = 255 - mask
    return mask


def seg_adaptive(gray: np.ndarray) -> np.ndarray:
    """Adaptive Gaussian thresholding."""
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 5
    )
    # Clean up with morphological ops
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # Pick center label
    h, w = mask.shape
    center_val = mask[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3].mean()
    if center_val < 128:
        mask = 255 - mask
    return mask


def seg_grabcut(img_rgb: np.ndarray) -> np.ndarray:
    """GrabCut initialized with center bounding box."""
    h, w = img_rgb.shape[:2]
    # Bounding box: inner 80% of the image
    margin_x = int(w * 0.1)
    margin_y = int(h * 0.1)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(img_rgb, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

    # 0=BG, 1=FG, 2=probable BG, 3=probable FG
    result = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    return result


def seg_local_variance(gray: np.ndarray, win: int = 15) -> np.ndarray:
    """Segment by local variance: high variance = textured turtle, low = smooth water."""
    gray_f = gray.astype(np.float32)
    mean = cv2.blur(gray_f, (win, win))
    mean_sq = cv2.blur(gray_f**2, (win, win))
    variance = mean_sq - mean**2
    variance = np.clip(variance, 0, None)

    # Normalize variance to 0-255
    var_norm = np.sqrt(variance)
    mx = var_norm.max()
    if mx > 0:
        var_norm = var_norm / mx * 255

    # Otsu threshold on variance map
    var_u8 = var_norm.astype(np.uint8)
    _, mask = cv2.threshold(var_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Fill holes: find largest contour and fill
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [largest], -1, 255, -1)
        mask = filled

    return mask


def seg_variance_convex(gray: np.ndarray, win: int = 15) -> np.ndarray:
    """Local variance + convex hull."""
    base = seg_local_variance(gray, win)
    contours, _ = cv2.findContours(base, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return base
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    result = np.zeros_like(base)
    cv2.drawContours(result, [hull], -1, 255, -1)
    return result


def seg_variance_ellipse(gray: np.ndarray, win: int = 15) -> np.ndarray:
    """Local variance + fitted ellipse."""
    base = seg_local_variance(gray, win)
    contours, _ = cv2.findContours(base, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return base
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 5:  # fitEllipse needs at least 5 points
        return base
    ellipse = cv2.fitEllipse(largest)
    result = np.zeros_like(base)
    cv2.ellipse(result, ellipse, 255, -1)
    return result


def load_sam_mask(path: str) -> np.ndarray | None:
    """Load SAM mask from padded data directory."""
    p = Path(path)
    sname = f"{p.parent.name}_{p.stem}"
    mask_path = PADDED_DATA / sname / "mask.png"
    if mask_path.exists():
        return np.array(Image.open(mask_path).convert("L"))
    return None


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.3) -> np.ndarray:
    """Overlay binary mask on image with colored tint."""
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    overlay = img.copy()
    mask_bool = mask > 127
    overlay[mask_bool] = (
        overlay[mask_bool].astype(np.float32) * (1 - alpha)
        + np.array(color, dtype=np.float32) * alpha
    ).astype(np.uint8)
    # Draw contour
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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA_ROOT / "metadata.csv")
    turtles = meta[(meta["dataset"] == "SeaTurtleID2022") & (meta["split"] == "train")].copy()
    manifest = load_manifest()

    # Select samples with SAM masks for comparison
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
                    "image_id": row["image_id"],
                    "orientation": orient,
                    "img_path": str(img_path),
                    "meta_path": row["path"],
                }
            )
            count += 1
            if count >= 2:
                break

    n_rows = len(samples)
    print(f"Selected {n_rows} images")

    method_names = [
        "Enhanced",
        "Local\nvariance",
        "Variance\n+ convex",
        "Variance\n+ ellipse",
        "GrabCut",
        "SAM\n(reference)",
    ]
    n_cols = len(method_names)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle("Binary Segmentation Methods on Enhanced Grayscale", fontsize=14, y=1.005)
    for j, name in enumerate(method_names):
        axes[0, j].set_title(name, fontsize=9, fontweight="bold")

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

        # Run segmentation methods
        masks = {
            "variance": seg_local_variance(gray_enhanced),
            "convex": seg_variance_convex(gray_enhanced),
            "ellipse": seg_variance_ellipse(gray_enhanced),
            "grabcut": seg_grabcut(img_rgb),
            "sam": sam_mask,
        }

        # Display enhanced image
        axes[i, 0].imshow(gray_enhanced, cmap="gray")
        axes[i, 0].axis("off")
        axes[i, 0].set_ylabel(s["orientation"], fontsize=9, rotation=0, labelpad=40, va="center")

        # Display each mask as overlay on enhanced image
        for j, key in enumerate(["variance", "convex", "ellipse", "grabcut", "sam"]):
            overlay = overlay_mask(gray_enhanced, masks[key])
            axes[i, j + 1].imshow(overlay)
            axes[i, j + 1].axis("off")

            # Show IoU with SAM as reference
            if key != "sam":
                intersection = ((masks[key] > 127) & (sam_mask > 127)).sum()
                union = ((masks[key] > 127) | (sam_mask > 127)).sum()
                iou = intersection / max(union, 1)
                axes[i, j + 1].set_xlabel(f"IoU: {iou:.2f}", fontsize=7)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "segmentation_methods_gallery.png"
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    print(f"Saved: {out_path}")

    # Print size
    import os

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"Size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
