"""
Lynx Pipeline — Step 1: SAM2 Foreground Segmentation.

Generates a binary foreground mask per image using SAM2's automatic mask
generator.  Falls back to a full-ones mask on failure so downstream code
never receives None.
"""
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .config import PipelineConfig

logger = logging.getLogger(__name__)


def _load_sam2_generator(cfg: PipelineConfig):
    """Lazy-load SAM2 automatic mask generator."""
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    # sam2 checkpoint shipped with the pip package
    sam2_model = build_sam2(
        config_file="sam2_hiera_s.yaml",
        ckpt_path=None,  # auto-downloaded
        device=cfg.device,
    )
    generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=cfg.sam_points_per_side,
        pred_iou_thresh=cfg.sam_pred_iou_thresh,
        stability_score_thresh=cfg.sam_stability_score_thresh,
    )
    return generator


def _load_sam2_hf_generator(cfg: PipelineConfig):
    """Load SAM2 via the HuggingFace pipeline (more portable)."""
    from transformers import pipeline as hf_pipeline

    generator = hf_pipeline(
        "mask-generation",
        model=cfg.sam_model_id,
        device=0 if cfg.device == "cuda" else -1,
        points_per_batch=cfg.sam_points_per_side,
    )
    return generator


_SAM_MAX_SIDE = 1024  # resize before SAM to fit V100 16 GB


def _resize_for_sam(img: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
    """Resize so longest side ≤ _SAM_MAX_SIDE.  Returns (resized, original_size)."""
    orig_size = (img.width, img.height)
    w, h = orig_size
    if max(w, h) <= _SAM_MAX_SIDE:
        return img, orig_size
    scale = _SAM_MAX_SIDE / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    return img.resize((new_w, new_h), Image.LANCZOS), orig_size


def generate_mask_hf(img: Image.Image, generator) -> np.ndarray:
    """Generate a foreground mask using the HuggingFace SAM2 pipeline."""
    img_small, orig_size = _resize_for_sam(img)
    outputs = generator(img_small, points_per_batch=16)
    masks = outputs["masks"]  # list of PIL masks or numpy arrays
    if not masks:
        return np.ones((img.height, img.width), dtype=np.uint8)

    # Pick the largest mask as the primary foreground object
    best_mask = None
    best_area = 0
    for m in masks:
        m_np = np.asarray(m).astype(np.uint8)
        area = m_np.sum()
        if area > best_area:
            best_area = area
            best_mask = m_np
    if best_mask is None:
        return np.ones((img.height, img.width), dtype=np.uint8)

    # Resize mask back to original image size if we downscaled
    if (orig_size[0], orig_size[1]) != (img_small.width, img_small.height):
        best_mask = cv2.resize(best_mask, orig_size, interpolation=cv2.INTER_NEAREST)
    return best_mask


def generate_masks_batch(
    image_paths: list[str],
    cfg: PipelineConfig,
    cache_dir: Path | None = None,
) -> list[np.ndarray]:
    """Generate foreground masks for a list of images.

    Uses HuggingFace SAM2 pipeline.  If a cached mask exists on disk
    it is loaded instead of re-computing.

    Returns:
        List of H×W uint8 binary masks (0/1).
    """
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

    generator = None  # lazy init
    masks = []

    for i, p in enumerate(image_paths):
        stem = Path(p).stem

        # Check disk cache
        if cache_dir is not None:
            cached = cache_dir / f"{stem}_mask.npz"
            if cached.exists():
                masks.append(np.load(cached)["mask"])
                continue

        # Lazy load
        if generator is None:
            logger.info("Loading SAM2 model (%s) ...", cfg.sam_model_id)
            generator = _load_sam2_hf_generator(cfg)

        img = Image.open(p).convert("RGB")
        try:
            mask = generate_mask_hf(img, generator)
        except Exception:
            logger.warning("SAM2 failed on %s — using full mask", p, exc_info=True)
            mask = np.ones((img.height, img.width), dtype=np.uint8)
            torch.cuda.empty_cache()  # recover from OOM

        # Ensure binary uint8 0/1
        mask = (mask > 0).astype(np.uint8)

        # Save to cache
        if cache_dir is not None:
            np.savez_compressed(cache_dir / f"{stem}_mask.npz", mask=mask)

        masks.append(mask)

        if (i + 1) % 50 == 0:
            logger.info("  Segmentation: %d / %d", i + 1, len(image_paths))

    return masks
