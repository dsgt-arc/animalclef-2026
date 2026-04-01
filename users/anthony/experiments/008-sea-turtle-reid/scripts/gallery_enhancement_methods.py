"""Compare artifact-free enhancement methods on turtle images.

Shows: Original | Retinex | Unsharp | Homomorphic | SAM masked | SAM + hist stretch

Usage:
    ~/scratch/animalclef-2026/.venv-turtle-reid/bin/python scripts/gallery_enhancement_methods.py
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


# --- Enhancement methods ---


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert to grayscale single channel."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def gray3(gray: np.ndarray) -> np.ndarray:
    """Single-channel gray to 3-channel for display."""
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def gray_retinex(img: np.ndarray, sigmas=(15, 80, 250)) -> np.ndarray:
    """Grayscale + multi-scale Retinex."""
    gray = to_gray(img).astype(np.float64) + 1.0
    result = np.zeros_like(gray)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(gray, (0, 0), sigma)
        result += np.log(gray) - np.log(blur + 1.0)
    result /= len(sigmas)
    mn, mx = result.min(), result.max()
    if mx > mn:
        result = (result - mn) / (mx - mn) * 255
    return gray3(result.astype(np.uint8))


def gray_unsharp(img: np.ndarray, sigma: int = 5, strength: float = 1.5) -> np.ndarray:
    """Grayscale + unsharp masking."""
    gray = to_gray(img).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    sharp = gray + strength * (gray - blur)
    return gray3(np.clip(sharp, 0, 255).astype(np.uint8))


def gray_homomorphic(
    img: np.ndarray, cutoff: float = 30, gamma_h: float = 2.0, gamma_l: float = 0.5
) -> np.ndarray:
    """Grayscale + homomorphic filtering."""
    gray = to_gray(img).astype(np.float64) + 1.0
    log_ch = np.log(gray)

    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    dft = np.fft.fft2(log_ch)
    dft_shift = np.fft.fftshift(dft)

    u = np.arange(rows).reshape(-1, 1) - crow
    v = np.arange(cols).reshape(1, -1) - ccol
    d_sq = u**2 + v**2
    h = (gamma_h - gamma_l) * (1 - np.exp(-d_sq / (2 * cutoff**2))) + gamma_l

    filtered = dft_shift * h
    idft = np.fft.ifft2(np.fft.ifftshift(filtered))
    out = np.exp(np.real(idft)) - 1.0

    mn, mx = out.min(), out.max()
    if mx > mn:
        out = (out - mn) / (mx - mn) * 255
    return gray3(np.clip(out, 0, 255).astype(np.uint8))


def gray_hist_stretch(img: np.ndarray) -> np.ndarray:
    """Grayscale + percentile-based histogram stretch."""
    gray = to_gray(img).astype(np.float32)
    lo = np.percentile(gray, 1)
    hi = np.percentile(gray, 99)
    if hi > lo:
        gray = (gray - lo) / (hi - lo) * 255
    return gray3(np.clip(gray, 0, 255).astype(np.uint8))


def gray_hist_unsharp(img: np.ndarray, sigma: int = 5, strength: float = 1.5) -> np.ndarray:
    """Grayscale + histogram stretch + unsharp masking."""
    gray = to_gray(img).astype(np.float32)
    # Hist stretch first
    lo = np.percentile(gray, 1)
    hi = np.percentile(gray, 99)
    if hi > lo:
        gray = (gray - lo) / (hi - lo) * 255
    gray = np.clip(gray, 0, 255)
    # Then unsharp
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    sharp = gray + strength * (gray - blur)
    return gray3(np.clip(sharp, 0, 255).astype(np.uint8))


# --- Data loading ---


def load_manifest() -> pd.DataFrame:
    chunks = sorted(SR_DIR.glob("manifest_chunk*.csv"))
    dfs = [pd.read_csv(c) for c in chunks]
    return pd.concat(dfs, ignore_index=True)


def padded_sample_name(path_str: str) -> str:
    p = Path(path_str)
    return f"{p.parent.name}_{p.stem}"


def get_best_image(image_id, path: str, manifest: pd.DataFrame) -> Path:
    match = manifest[manifest["image_id"] == image_id]
    if len(match) > 0:
        sr_path = Path(match.iloc[0]["sr_path"])
        if sr_path.exists():
            return sr_path
    return DATA_ROOT / path


def load_sam_mask(path: str) -> np.ndarray | None:
    """Try to load SAM mask from padded data directory."""
    sname = padded_sample_name(path)
    mask_path = PADDED_DATA / sname / "mask.png"
    if mask_path.exists():
        mask = np.array(Image.open(mask_path).convert("L"))
        return mask
    return None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA_ROOT / "metadata.csv")
    turtles = meta[(meta["dataset"] == "SeaTurtleID2022") & (meta["split"] == "train")].copy()
    manifest = load_manifest()

    # Select 12 diverse images (mix of orientations, with SAM masks available)
    orientations = ["left", "right", "topleft", "topright", "top"]
    n_per_orient = 2
    samples = []

    for orient in orientations:
        subset = turtles[turtles["orientation"] == orient]
        picked = subset.sample(n=min(30, len(subset)), random_state=42)
        count = 0
        for _, row in picked.iterrows():
            img_path = get_best_image(row["image_id"], row["path"], manifest)
            if not img_path.exists():
                continue
            samples.append(
                {
                    "image_id": row["image_id"],
                    "orientation": orient,
                    "img_path": str(img_path),
                }
            )
            count += 1
            if count >= n_per_orient:
                break

    print(f"Selected {len(samples)} images with SAM masks")

    method_names = [
        "Original",
        "Gray",
        "Gray +\nhist stretch",
        "Gray +\nUnsharp",
        "Gray +\nRetinex",
        "Gray +\nHomomorphic",
        "Gray + hist\n+ unsharp",
    ]
    n_cols = len(method_names)
    n_rows = len(samples)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle("Grayscale Enhancement Methods (no CLAHE)", fontsize=14, y=1.005)

    for j, name in enumerate(method_names):
        axes[0, j].set_title(name, fontsize=8, fontweight="bold")

    for i, s in enumerate(samples):
        img = np.array(
            Image.open(s["img_path"])
            .convert("RGB")
            .resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)
        )

        enhanced = [
            img,
            gray3(to_gray(img)),
            gray_hist_stretch(img),
            gray_unsharp(img),
            gray_retinex(img),
            gray_homomorphic(img),
            gray_hist_unsharp(img),
        ]

        for j, result in enumerate(enhanced):
            axes[i, j].imshow(result)
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_ylabel(
                    f"{s['orientation']}",
                    fontsize=9,
                    rotation=0,
                    labelpad=40,
                    va="center",
                )

    plt.tight_layout()
    out_path = OUTPUT_DIR / "enhancement_methods_gallery.png"
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
