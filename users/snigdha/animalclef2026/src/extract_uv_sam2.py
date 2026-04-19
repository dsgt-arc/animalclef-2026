#!/usr/bin/env python3
"""Extract Fauna3D UV textures with SAM 2 background removal + MSRCR enhancement.

Pipeline
--------
Phase 0 – SAM 2 segmentation
    Run SAM2AutomaticMaskGenerator on each image; select the foreground animal
    mask (largest mask covering 1.5–75 % of the image with centroid inside the
    middle 70 % of the frame).  Falls back to no mask if none qualifies.
    Saved as: {sam2_mask_dir}/{stem}_mask.png  (uint8, 0/255)

Phase 1 – MSRCR enhancement
    Multi-Scale Retinex with Colour Restoration applied to nighttime images
    (mean brightness < threshold).  Uses the enhanced-image cache from a prior
    extract_uv_msrcr.py run when available, otherwise re-enhances.
    Saved as: {enhanced_img_dir}/{stem}.png

Phase 2 – Fauna3D UV extraction
    extract_uv_textures_batch() multiplies the SAM 2 mask into the
    MSRCR-enhanced image tensor before Fauna inference, so the encoder only
    ever sees animal pixels against a black background.
    Output: {output_uv_dir}/{stem}_uv.npy  (same format as uv_textures/)

Background
----------
The existing UV textures in uv_textures/ and uv_textures_msrcr/ were both
extracted without any foreground mask (the mask lookup in extract_uv_msrcr.py
looks for .png files but the cache stores .npz files, so masks never loaded).
SAM 2 generates high-quality per-pixel animal masks in ~0.2 s/image on A100,
providing clean foreground isolation before Fauna3D.

Usage
-----
  python src/extract_uv_sam2.py \
      --data-dir /scratch/AnimalCLEF2026 \
      --cache-dir /scratch/AnimalCLEF2026/lynx_cache \
      --sam2-checkpoint /scratch/AnimalCLEF2026/sam2_checkpoints/sam2.1_hiera_large.pt \
      --device cuda \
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
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MSRCR (duplicated from extract_uv_msrcr.py for standalone operation)
# ---------------------------------------------------------------------------

def _msrcr(
    img_bgr: np.ndarray,
    sigmas: tuple[int, ...] = (15, 80, 250),
    alpha: float = 125.0,
    beta: float = 46.0,
    G: float = 192.0,
    b: float = -30.0,
) -> np.ndarray:
    eps = 1e-6
    img = img_bgr.astype(np.float32)

    msr = np.zeros_like(img)
    w = 1.0 / len(sigmas)
    for sigma in sigmas:
        ksize = 2 * int(3 * sigma) + 1
        blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
        msr += w * (np.log(img + eps) - np.log(blurred + eps))

    channel_sum = img.sum(axis=2, keepdims=True) + eps
    crf = beta * (np.log(alpha * img + eps) - np.log(channel_sum))
    msrcr = msr * crf

    for c in range(3):
        mn = msrcr[:, :, c].mean()
        std = msrcr[:, :, c].std()
        msrcr[:, :, c] = G * ((msrcr[:, :, c] - mn) / (std + eps)) + b

    return np.clip(msrcr + 128, 0, 255).astype(np.uint8)


def _mean_brightness(bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())


# ---------------------------------------------------------------------------
# SAM 2 mask selection
# ---------------------------------------------------------------------------

def select_animal_mask(
    masks: list[dict],
    img_h: int,
    img_w: int,
    min_area_frac: float = 0.015,
    max_area_frac: float = 0.75,
    centroid_margin: float = 0.15,
) -> np.ndarray | None:
    """Pick the best foreground-animal mask from SAM 2 automatic output.

    Strategy: among masks whose fractional area is in [min_area_frac,
    max_area_frac] and whose centroid lies within the centre
    (1-2*centroid_margin) crop, return the largest one.

    Returns a uint8 binary mask (values 0/1) or None if no candidate found.
    """
    img_area = img_h * img_w
    candidates: list[tuple[int, np.ndarray]] = []

    for info in masks:
        seg = info["segmentation"]  # bool H×W
        area = int(seg.sum())
        area_frac = area / img_area

        if not (min_area_frac <= area_frac <= max_area_frac):
            continue

        ys, xs = np.where(seg)
        if len(ys) == 0:
            continue
        cy = ys.mean() / img_h
        cx = xs.mean() / img_w
        lo, hi = centroid_margin, 1.0 - centroid_margin
        if not (lo <= cy <= hi and lo <= cx <= hi):
            continue

        candidates.append((area, seg.astype(np.uint8)))

    if not candidates:
        return None

    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][1]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True,
                   help="Root scratch directory containing metadata.csv and images/")
    p.add_argument("--cache-dir", required=True,
                   help="Directory for cached intermediates")
    p.add_argument("--sam2-checkpoint", required=True,
                   help="Path to sam2.1_hiera_large.pt (or other SAM 2 checkpoint)")
    p.add_argument("--sam2-config",
                   default="configs/sam2.1/sam2.1_hiera_l.yaml",
                   help="SAM 2 hydra config relative to sam2 package "
                        "(default: configs/sam2.1/sam2.1_hiera_l.yaml)")
    p.add_argument("--output-uv-dir", default=None,
                   help="Where to write {stem}_uv.npy files. "
                        "Defaults to {cache_dir}/uv_textures_sam2_msrcr/")
    p.add_argument("--sam2-mask-dir", default=None,
                   help="Where to write SAM 2 mask PNGs. "
                        "Defaults to {cache_dir}/sam2_masks/")
    p.add_argument("--enhanced-img-dir", default=None,
                   help="Where to read/write MSRCR-enhanced images. "
                        "Defaults to {cache_dir}/enhanced_images_msrcr/")
    p.add_argument("--metadata", default="metadata.csv")
    p.add_argument("--split", default="train")
    p.add_argument("--species", default="lynx")
    p.add_argument("--brightness-threshold", type=float, default=80.0,
                   help="Mean brightness below which MSRCR is applied (default: 80)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--texture-resolution", type=int, default=512)
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip images whose UV .npy already exists in output-uv-dir")
    p.add_argument("--max-images", type=int, default=None,
                   help="Limit to first N images (smoke test)")
    p.add_argument("--sam2-only", action="store_true",
                   help="Run only Phase 0 (SAM 2 mask generation), skip Fauna3D")
    p.add_argument("--points-per-side", type=int, default=32,
                   help="SAM 2 grid density for automatic mask generator (default: 32)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    t0 = time.time()

    data_dir   = Path(args.data_dir)
    cache_dir  = Path(args.cache_dir)
    out_uv_dir = Path(args.output_uv_dir) if args.output_uv_dir \
                 else cache_dir / "uv_textures_sam2_msrcr"
    mask_dir   = Path(args.sam2_mask_dir) if args.sam2_mask_dir \
                 else cache_dir / "sam2_masks"
    enh_dir    = Path(args.enhanced_img_dir) if args.enhanced_img_dir \
                 else cache_dir / "enhanced_images_msrcr"

    for d in (out_uv_dir, mask_dir, enh_dir):
        d.mkdir(parents=True, exist_ok=True)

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
        logger.info("Limited to first %d images (smoke test)", args.max_images)

    logger.info("Processing %d images (split=%s, species=%s)",
                len(meta), args.split, args.species)

    def _rel(row: pd.Series) -> str:
        return row.get("file_path", row.get("path", row.get("image_path", "")))

    # ── Phase 0: SAM 2 mask generation ──────────────────────────────────────
    logger.info("=== Phase 0: SAM 2 Mask Generation ===")
    logger.info("Checkpoint: %s", args.sam2_checkpoint)

    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    sam2_model = build_sam2(
        args.sam2_config,
        args.sam2_checkpoint,
        device=args.device,
        apply_postprocessing=False,
    )
    mask_generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=args.points_per_side,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.85,
        box_nms_thresh=0.7,
    )

    sam2_masks: list[np.ndarray | None] = []
    n_found = 0
    n_cached = 0
    n_fallback = 0

    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="SAM 2"):
        rel = _rel(row)
        stem = Path(rel).stem
        mask_path = mask_dir / f"{stem}_mask.png"

        if mask_path.exists():
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            sam2_masks.append((m > 127).astype(np.uint8) if m is not None else None)
            n_cached += 1
            continue

        src_path = data_dir / rel
        bgr = cv2.imread(str(src_path))
        if bgr is None:
            logger.warning("Cannot read %s — skipping SAM 2", src_path)
            sam2_masks.append(None)
            n_fallback += 1
            continue

        # SAM 2 expects RGB
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        all_masks = mask_generator.generate(rgb)

        h, w = bgr.shape[:2]
        best = select_animal_mask(all_masks, h, w)

        if best is not None:
            cv2.imwrite(str(mask_path), best * 255)
            sam2_masks.append(best)
            n_found += 1
        else:
            # Save a full-image mask so we don't re-run SAM 2 for this image
            full_mask = np.ones((h, w), dtype=np.uint8) * 255
            cv2.imwrite(str(mask_path), full_mask)
            sam2_masks.append(np.ones((h, w), dtype=np.uint8))
            n_fallback += 1
            logger.debug("No qualifying mask for %s — using full image", rel)

    logger.info(
        "SAM 2 complete: %d new masks, %d fallback (full img), %d cached",
        n_found, n_fallback, n_cached,
    )

    # Free SAM 2 GPU memory before Fauna3D
    del mask_generator
    del sam2_model
    torch.cuda.empty_cache()

    if args.sam2_only:
        logger.info("--sam2-only set — stopping before Fauna3D extraction.")
        return

    # ── Phase 1: MSRCR enhancement ───────────────────────────────────────────
    logger.info("=== Phase 1: MSRCR Enhancement ===")
    logger.info("Using enhanced-image cache at %s", enh_dir)

    enhanced_paths: list[str] = []
    n_enhanced = 0
    n_enh_cached = 0
    n_daytime = 0

    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Enhancing"):
        rel = _rel(row)
        stem = Path(rel).stem
        enh_path = enh_dir / f"{stem}.png"

        if enh_path.exists():
            enhanced_paths.append(str(enh_path))
            n_enh_cached += 1
            continue

        src_path = data_dir / rel
        bgr = cv2.imread(str(src_path))
        if bgr is None:
            logger.warning("Cannot read %s", src_path)
            enhanced_paths.append(str(src_path))
            continue

        if _mean_brightness(bgr) < args.brightness_threshold:
            bgr = _msrcr(bgr)
            n_enhanced += 1
        else:
            n_daytime += 1

        cv2.imwrite(str(enh_path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        enhanced_paths.append(str(enh_path))

    logger.info(
        "Enhancement: %d nighttime enhanced, %d daytime unchanged, %d cached",
        n_enhanced, n_daytime, n_enh_cached,
    )

    # ── Phase 2: Fauna3D UV extraction ──────────────────────────────────────
    logger.info("=== Phase 2: Fauna3D UV Extraction ===")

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

    # Filter to unextracted images when --skip-existing
    if args.skip_existing:
        todo_paths, todo_masks = [], []
        n_skip = 0
        for ep, mask, (_, row) in zip(enhanced_paths, sam2_masks, meta.iterrows()):
            stem = Path(_rel(row)).stem
            if (out_uv_dir / f"{stem}_uv.npy").exists():
                n_skip += 1
            else:
                todo_paths.append(ep)
                todo_masks.append(mask)
        logger.info("Skipping %d existing, running Fauna on %d", n_skip, len(todo_paths))
    else:
        todo_paths = enhanced_paths
        todo_masks = sam2_masks

    if not todo_paths:
        logger.info("All UV textures already exist — nothing to do.")
        return

    from lynx_pipeline.structure import FaunaStructure
    logger.info("Loading Fauna3D model…")
    fauna = FaunaStructure(cfg)
    _ = fauna.model  # trigger lazy load

    logger.info(
        "Extracting UV textures from %d images → %s  (SAM2 masks: %d non-None)",
        len(todo_paths),
        out_uv_dir,
        sum(m is not None for m in todo_masks),
    )
    extract_uv_textures_batch(
        image_paths=todo_paths,
        masks=todo_masks,
        fauna_wrapper=fauna,
        cfg=cfg,
        cache_dir=out_uv_dir,
    )

    n_written = len(list(out_uv_dir.glob("*_uv.npy")))
    elapsed = time.time() - t0
    logger.info(
        "Done: %d UV textures in %s (%.1f min total)",
        n_written, out_uv_dir, elapsed / 60,
    )


if __name__ == "__main__":
    main()
