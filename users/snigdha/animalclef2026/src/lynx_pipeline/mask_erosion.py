"""
Lynx Pipeline — Step 2: Mask Erosion.

Erode the binary foreground mask to remove edge artifacts (fur boundary,
background bleed).  This ensures keypoints are extracted from the interior
of the animal body only.
"""
import logging

import cv2
import numpy as np

from .config import PipelineConfig

logger = logging.getLogger(__name__)


def erode_mask(mask: np.ndarray, kernel_size: int = 10) -> np.ndarray:
    """Erode a binary (0/1 uint8) mask by *kernel_size* pixels.

    Returns the eroded mask. If erosion annihilates the mask entirely
    (too small an animal), returns the original mask unchanged.
    """
    if kernel_size <= 0:
        return mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    eroded = cv2.erode(mask, kernel, iterations=1)
    if eroded.sum() == 0:
        logger.debug(
            "Erosion with k=%d annihilated mask (%d px) — keeping original",
            kernel_size,
            mask.sum(),
        )
        return mask
    return eroded


def erode_masks(
    masks: list[np.ndarray],
    cfg: PipelineConfig,
) -> list[np.ndarray]:
    """Batch-erode a list of masks using the configured kernel size."""
    eroded = []
    total_before = 0
    total_after = 0
    for m in masks:
        before = int(m.sum())
        em = erode_mask(m, cfg.erosion_kernel_size)
        after = int(em.sum())
        total_before += before
        total_after += after
        eroded.append(em)
    logger.info(
        "Mask erosion (k=%d): %d total px → %d total px (%.1f%% kept)",
        cfg.erosion_kernel_size,
        total_before,
        total_after,
        100.0 * total_after / max(total_before, 1),
    )
    return eroded
