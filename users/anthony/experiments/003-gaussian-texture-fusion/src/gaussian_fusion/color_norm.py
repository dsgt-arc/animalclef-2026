"""Grayscale detection and affine color normalization.

Camera trap images vary wildly in exposure, white balance, and modality
(visible vs infrared).  This module provides:

1. ``detect_grayscale`` — flag IR/grayscale images so they can be excluded
   from color statistics or down-weighted.
2. ``compute_foreground_stats`` — per-channel mean/std over foreground pixels.
3. ``normalize_colors`` — affine transform to match a reference distribution.
"""

import numpy as np
import torch


def detect_grayscale(
    image: np.ndarray | torch.Tensor,
    mask: np.ndarray | None = None,
    threshold: float = 0.02,
) -> bool:
    """Return True if the image is effectively grayscale (e.g. IR camera trap).

    Computes the mean absolute difference between the per-pixel max and min
    channel values over foreground pixels.  If this "chroma spread" is below
    ``threshold``, the image is considered grayscale.

    Args:
        image: ``[H, W, 3]`` or ``[3, H, W]`` float in [0, 1].
        mask: Optional ``[H, W]`` binary mask (1 = foreground).
        threshold: Chroma spread cutoff.
    """
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()

    # Ensure HWC
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))

    pixels = image.reshape(-1, 3)

    if mask is not None:
        flat_mask = mask.ravel().astype(bool)
        pixels = pixels[flat_mask]

    if len(pixels) == 0:
        return True

    chroma_spread = (pixels.max(axis=1) - pixels.min(axis=1)).mean()
    return float(chroma_spread) < threshold


def compute_foreground_stats(
    image: np.ndarray | torch.Tensor,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std over foreground pixels.

    Args:
        image: ``[H, W, 3]`` or ``[3, H, W]`` float in [0, 1].
        mask: Optional ``[H, W]`` binary mask (1 = foreground).

    Returns:
        ``(mean, std)`` each ``[3]`` float32.
    """
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()

    if image.ndim == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))

    pixels = image.reshape(-1, 3).astype(np.float32)

    if mask is not None:
        flat_mask = mask.ravel().astype(bool)
        pixels = pixels[flat_mask]

    if len(pixels) == 0:
        return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)

    mean = pixels.mean(axis=0)
    std = pixels.std(axis=0).clip(min=1e-6)
    return mean, std


def normalize_colors(
    pixels: np.ndarray | torch.Tensor,
    src_mean: np.ndarray,
    src_std: np.ndarray,
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
) -> np.ndarray:
    """Affine color normalization: ``(pixel - src_mean) / src_std * ref_std + ref_mean``.

    Args:
        pixels: ``[N, 3]`` float32 colors.
        src_mean, src_std: Per-channel stats of the source image.
        ref_mean, ref_std: Per-channel stats of the reference distribution.

    Returns:
        ``[N, 3]`` float32 normalized colors, clamped to [0, 1].
    """
    if isinstance(pixels, torch.Tensor):
        pixels = pixels.detach().cpu().numpy()

    pixels = pixels.astype(np.float32)
    src_std = np.clip(src_std, 1e-6, None)

    normalized = (pixels - src_mean) / src_std * ref_std + ref_mean
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)
