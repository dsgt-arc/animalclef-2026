#!/usr/bin/env python3
"""Re-extract Fauna3D UV textures from MSRCR-enhanced nighttime images.

Background
----------
The existing UV textures were extracted from raw camera-trap images, 86.8% of
which are nighttime (mean brightness < 80/255).  Fauna3D's 3D reconstruction
degrades badly on dark, noisy inputs, so the cached UV textures carry a lot of
low-quality entries for the nighttime majority.

This script applies Multi-Scale Retinex with Color Restoration (MSRCR) to
nighttime images before handing them to Fauna3D.  MSRCR separates surface
reflectance (the fur *pattern* — spots, rosettes) from scene illumination (how
dark it is), analogous to how astrophotographers darken sky background while
brightening stars.  The enhanced images expose spot texture much more clearly,
giving Fauna a cleaner signal for mesh reconstruction and UV texture sampling.

MSRCR formula (per-channel, log domain)
----------------------------------------
  MSR_i(x) = Σ_σ  w_σ · [log(I_i(x)+ε) − log(G_σ*I_i(x)+ε)]
  CRF_i(x) = β · [log(α·I_i(x)+ε) − log(Σ_j I_j(x)+ε)]
  MSRCR_i  = MSR_i · CRF_i
  output   = clip-shift-scale to [0, 255]

Scales σ = 15, 80, 250 px (standard MSRCR parameters).

Output
------
  {cache_dir}/uv_textures_msrcr/   — enhanced UV textures (.npy, same format
                                      as the original uv_textures/ cache)
  {cache_dir}/enhanced_images/     — MSRCR-enhanced images saved as PNG
                                      (daytime images are copied unchanged)

Usage
-----
  python src/extract_uv_msrcr.py \
      --data-dir /scratch/AnimalCLEF2026 \
      --cache-dir /scratch/AnimalCLEF2026/lynx_cache \
      --output-uv-dir /scratch/AnimalCLEF2026/lynx_cache/uv_textures_msrcr \
      --device cuda \
      --brightness-threshold 80 \
      --skip-existing
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MSRCR implementation
# ---------------------------------------------------------------------------

def _msrcr(
    img_bgr: np.ndarray,
    sigmas: tuple[int, ...] = (15, 80, 250),
    alpha: float = 125.0,
    beta: float = 46.0,
    G: float = 192.0,
    b: float = -30.0,
) -> np.ndarray:
    """Multi-Scale Retinex with Color Restoration.

    Args:
        img_bgr: (H, W, 3) uint8 BGR image.
        sigmas:  Gaussian blur scales (pixels).
        alpha:   CRF gain parameter.
        beta:    CRF amplification parameter.
        G, b:    Final gain/offset for output normalisation.

    Returns:
        (H, W, 3) uint8 BGR enhanced image.
    """
    eps = 1e-6
    img = img_bgr.astype(np.float32)

    # --- Multi-Scale Retinex (MSR) ---
    msr = np.zeros_like(img)
    w = 1.0 / len(sigmas)
    for sigma in sigmas:
        ksize = 2 * int(3 * sigma) + 1  # 3-sigma rule, odd kernel
        blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
        msr += w * (np.log(img + eps) - np.log(blurred + eps))

    # --- Color Restoration Function (CRF) ---
    # CRF_i = β · [log(α·I_i + ε) − log(Σ_j I_j + ε)]
    channel_sum = img.sum(axis=2, keepdims=True) + eps
    crf = beta * (np.log(alpha * img + eps) - np.log(channel_sum))

    msrcr = msr * crf

    # --- Per-channel normalisation: G*(x + b) then clip to [0,255] ---
    for c in range(3):
        mn, mx = msrcr[:, :, c].mean(), msrcr[:, :, c].std()
        msrcr[:, :, c] = G * ((msrcr[:, :, c] - mn) / (mx + eps)) + b

    out = np.clip(msrcr + 128, 0, 255).astype(np.uint8)
    return out


def enhance_nighttime_image(bgr: np.ndarray) -> np.ndarray:
    """Apply MSRCR to a single BGR uint8 image."""
    return _msrcr(bgr)


def mean_brightness(bgr: np.ndarray) -> float:
    """Gray mean brightness of a BGR image, in [0, 255]."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True,
                   help="Root scratch directory containing metadata.csv and images/")
    p.add_argument("--cache-dir", required=True,
                   help="Directory with existing uv_textures/ and masks/")
    p.add_argument("--output-uv-dir", default=None,
                   help="Where to write new *_uv.npy files. "
                        "Defaults to {cache_dir}/uv_textures_msrcr/")
    p.add_argument("--enhanced-img-dir", default=None,
                   help="Where to write enhanced PNG images. "
                        "Defaults to {cache_dir}/enhanced_images_msrcr/")
    p.add_argument("--metadata", default="metadata.csv",
                   help="Filename of metadata CSV inside data-dir (default: metadata.csv)")
    p.add_argument("--split", default="train",
                   help="Which split to process: train, test, or all (default: train)")
    p.add_argument("--species", default="lynx",
                   help="Filter to this species value in metadata (default: lynx). Use 'all' to skip filter.")
    p.add_argument("--brightness-threshold", type=float, default=80.0,
                   help="Mean brightness [0-255] below which a image is "
                        "considered nighttime and will be MSRCR-enhanced "
                        "(default: 80)")
    p.add_argument("--device", default="cuda",
                   help="torch device (default: cuda)")
    p.add_argument("--texture-resolution", type=int, default=512)
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip images whose UV .npy already exists in output-uv-dir")
    p.add_argument("--enhance-only", action="store_true",
                   help="Only write enhanced images; skip Fauna3D UV extraction")
    p.add_argument("--max-images", type=int, default=None,
                   help="Limit to first N images (useful for a quick smoke test)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    t0 = time.time()

    data_dir  = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_uv_dir = Path(args.output_uv_dir) if args.output_uv_dir else cache_dir / "uv_textures_msrcr"
    enh_dir    = Path(args.enhanced_img_dir) if args.enhanced_img_dir else cache_dir / "enhanced_images_msrcr"

    out_uv_dir.mkdir(parents=True, exist_ok=True)
    enh_dir.mkdir(parents=True, exist_ok=True)

    # ── Load metadata ────────────────────────────────────────────────────────
    meta_path = data_dir / args.metadata
    logger.info("Loading metadata from %s", meta_path)
    meta = pd.read_csv(meta_path)

    if args.split != "all":
        meta = meta[meta["split"] == args.split].copy()
    if args.species != "all" and "species" in meta.columns:
        meta = meta[meta["species"] == args.species].copy()
    meta = meta.reset_index(drop=True)

    if args.max_images:
        meta = meta.iloc[: args.max_images].copy()
        logger.info("Limited to first %d images", args.max_images)

    logger.info("Processing %d images (split=%s)", len(meta), args.split)

    # ── Phase 1: MSRCR enhancement ───────────────────────────────────────────
    logger.info("=== Phase 1: MSRCR Enhancement ===")
    logger.info("Brightness threshold for nighttime: %.1f / 255", args.brightness_threshold)

    enhanced_paths: list[str] = []
    n_nighttime = 0
    n_already_done = 0

    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Enhancing"):
        rel = row.get("file_path", row.get("path", row.get("image_path", "")))
        src_path = data_dir / rel
        stem = Path(rel).stem
        enh_path = enh_dir / f"{stem}.png"

        if enh_path.exists():
            n_already_done += 1
            enhanced_paths.append(str(enh_path))
            continue

        bgr = cv2.imread(str(src_path))
        if bgr is None:
            logger.warning("Could not read %s — skipping", src_path)
            enhanced_paths.append(str(src_path))  # fall back to original
            continue

        lum = mean_brightness(bgr)
        if lum < args.brightness_threshold:
            bgr_enh = enhance_nighttime_image(bgr)
            n_nighttime += 1
        else:
            bgr_enh = bgr  # daytime: pass through unchanged

        cv2.imwrite(str(enh_path), bgr_enh, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        enhanced_paths.append(str(enh_path))

    logger.info(
        "Enhancement complete: %d nighttime enhanced, %d daytime unchanged, "
        "%d already cached",
        n_nighttime, len(meta) - n_nighttime - n_already_done, n_already_done,
    )

    if args.enhance_only:
        logger.info("--enhance-only set — stopping before Fauna3D extraction.")
        logger.info("Enhanced images saved to %s", enh_dir)
        return

    # ── Phase 2: Fauna3D UV extraction ──────────────────────────────────────
    logger.info("=== Phase 2: Fauna3D UV Extraction ===")

    # Add src to sys.path so lynx_pipeline imports resolve
    src_dir = Path(__file__).resolve().parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from lynx_pipeline.config import PipelineConfig
    from lynx_pipeline.hybrid_global_uv import extract_uv_textures_batch

    cfg = PipelineConfig(
        data_dir=data_dir,
        cache_dir=cache_dir,
        device=args.device,
    )
    cfg.uv_texture_size = args.texture_resolution

    # Build mask list
    mask_dir = cache_dir / "masks"
    masks: list[np.ndarray | None] = []
    for _, row in meta.iterrows():
        rel = row.get("file_path", row.get("path", row.get("image_path", "")))
        stem = Path(rel).stem
        mask_path = mask_dir / f"{stem}.png"
        if mask_path.exists():
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            masks.append((m > 127).astype(np.uint8) if m is not None else None)
        else:
            masks.append(None)

    # Filter to only images not yet extracted (if --skip-existing)
    if args.skip_existing:
        todo_paths, todo_masks = [], []
        n_skip = 0
        for ep, mask, (_, row) in zip(enhanced_paths, masks, meta.iterrows()):
            rel = row.get("file_path", row.get("path", row.get("image_path", "")))
            stem = Path(rel).stem
            if (out_uv_dir / f"{stem}_uv.npy").exists():
                n_skip += 1
            else:
                todo_paths.append(ep)
                todo_masks.append(mask)
        logger.info("Skipping %d already-extracted, running Fauna on %d", n_skip, len(todo_paths))
    else:
        todo_paths = enhanced_paths
        todo_masks = masks

    if not todo_paths:
        logger.info("All UV textures already exist — nothing to do.")
        return

    # Load Fauna3D and extract UV textures
    from lynx_pipeline.structure import FaunaStructure
    logger.info("Loading Fauna3D model…")
    fauna = FaunaStructure(cfg)
    _ = fauna.model  # trigger lazy load now so timing is clear

    logger.info("Extracting UV textures from %d enhanced images → %s", len(todo_paths), out_uv_dir)
    extract_uv_textures_batch(
        image_paths=todo_paths,
        masks=todo_masks,
        fauna_wrapper=fauna,
        cfg=cfg,
        cache_dir=out_uv_dir,
    )

    # ── Summary ──────────────────────────────────────────────────────────────
    n_written = len(list(out_uv_dir.glob("*_uv.npy")))
    elapsed = time.time() - t0
    logger.info(
        "Done: %d UV textures in %s (%.1f min total)",
        n_written, out_uv_dir, elapsed / 60,
    )


if __name__ == "__main__":
    main()
