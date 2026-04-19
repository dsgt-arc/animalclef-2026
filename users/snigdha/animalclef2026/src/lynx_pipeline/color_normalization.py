"""
Lynx Pipeline — Nighttime Camera-Trap Color Normalization.

Lynx are nocturnal, so most camera-trap images suffer from:
  - Low light / near-infrared with no color
  - Heavy noise and low contrast
  - Non-uniform illumination from the IR flash

This module provides:
  1. CLAHE-based adaptive contrast boosting
  2. Brightness normalization to a target luminance
  3. A low-light camera-trap degradation simulator (for SR training pairs)
"""
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ── CLAHE contrast enhancement ────────────────────────────────────────────────

def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast-Limited Adaptive Histogram Equalization.

    Works in LAB colour space so only the lightness channel is modified,
    preserving any colour information that may exist.

    Args:
        image: BGR uint8 image (OpenCV convention).
        clip_limit: CLAHE clip limit (higher = more contrast).
        tile_grid_size: adaptive grid-cell count (width, height).

    Returns:
        Enhanced BGR uint8 image.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)
    lab_enhanced = cv2.merge([l_enhanced, a_chan, b_chan])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


# ── Brightness normalization ──────────────────────────────────────────────────

def normalize_brightness(
    image: np.ndarray,
    target_luminance: float = 128.0,
) -> np.ndarray:
    """Shift the mean luminance of an image to a target value.

    Uses the V channel from HSV so hue/saturation are preserved.

    Args:
        image: BGR uint8 image.
        target_luminance: desired mean V-channel value (0–255).

    Returns:
        Brightness-normalized BGR uint8 image.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    current_mean = v.mean()
    if current_mean < 1.0:
        # Near-black image — just return as-is to avoid /0
        return image
    scale = target_luminance / current_mean
    v = np.clip(v * scale, 0, 255)
    hsv_out = cv2.merge([h, s, v]).astype(np.uint8)
    return cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)


# ── White-balance via gray-world assumption ───────────────────────────────────

def gray_world_white_balance(image: np.ndarray) -> np.ndarray:
    """Apply gray-world white balance to correct color cast from IR flash.

    Args:
        image: BGR uint8 image.

    Returns:
        White-balanced BGR uint8 image.
    """
    img_f = image.astype(np.float32)
    avg_b, avg_g, avg_r = img_f[:, :, 0].mean(), img_f[:, :, 1].mean(), img_f[:, :, 2].mean()
    avg_all = (avg_b + avg_g + avg_r) / 3.0
    if avg_b < 1.0 or avg_g < 1.0 or avg_r < 1.0:
        return image
    img_f[:, :, 0] *= avg_all / avg_b
    img_f[:, :, 1] *= avg_all / avg_g
    img_f[:, :, 2] *= avg_all / avg_r
    return np.clip(img_f, 0, 255).astype(np.uint8)


# ── Camera-trap low-light degradation simulator ──────────────────────────────

def simulate_low_light(
    image: np.ndarray,
    darkness_factor: float = 0.3,
    noise_sigma: float = 25.0,
    jpeg_quality: int = 50,
) -> np.ndarray:
    """Simulate camera-trap low-light conditions for SR training pairs.

    Pipeline: darken → add Gaussian noise → JPEG compress.
    This produces (degraded, clean) pairs useful for super-resolution
    or denoising model training.

    Args:
        image: BGR uint8 image (the "clean" reference).
        darkness_factor: multiplicative brightness reduction (0–1).
        noise_sigma: std-dev of additive Gaussian noise.
        jpeg_quality: JPEG compression quality (lower = more artifacts).

    Returns:
        Degraded BGR uint8 image.
    """
    # 1. Darken
    img_f = image.astype(np.float32) * darkness_factor

    # 2. Add Gaussian noise
    rng = np.random.default_rng()
    noise = rng.normal(0, noise_sigma, img_f.shape).astype(np.float32)
    img_f = np.clip(img_f + noise, 0, 255)

    # 3. JPEG compression artifacts
    img_u8 = img_f.astype(np.uint8)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    _, encoded = cv2.imencode(".jpg", img_u8, encode_param)
    degraded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return degraded


# ── Full preprocessing pipeline ──────────────────────────────────────────────

def preprocess_nighttime(
    image: np.ndarray,
    clahe_clip: float = 3.0,
    target_luminance: float = 128.0,
    apply_white_balance: bool = True,
) -> np.ndarray:
    """Full nighttime camera-trap preprocessing pipeline.

    Order: white balance → brightness normalization → CLAHE.

    Args:
        image: BGR uint8 image.
        clahe_clip: CLAHE clip limit.
        target_luminance: target mean luminance.
        apply_white_balance: whether to apply gray-world WB.

    Returns:
        Preprocessed BGR uint8 image.
    """
    out = image.copy()
    if apply_white_balance:
        out = gray_world_white_balance(out)
    out = normalize_brightness(out, target_luminance=target_luminance)
    out = apply_clahe(out, clip_limit=clahe_clip)
    return out


def is_nighttime_image(image: np.ndarray, luminance_threshold: float = 60.0) -> bool:
    """Heuristic: detect if an image is a nighttime/low-light capture.

    Uses the mean V channel in HSV as a proxy for overall brightness.

    Args:
        image: BGR uint8 image.
        luminance_threshold: images below this mean V are considered nighttime.

    Returns:
        True if the image is likely a low-light camera-trap capture.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean()) < luminance_threshold


# ── Batch preprocessing ──────────────────────────────────────────────────────

def preprocess_images_batch(
    image_paths: list[str],
    output_dir: Path,
    clahe_clip: float = 3.0,
    target_luminance: float = 128.0,
    apply_white_balance: bool = True,
    only_nighttime: bool = True,
    luminance_threshold: float = 60.0,
) -> list[str]:
    """Preprocess a batch of images, saving enhanced versions to output_dir.

    Args:
        image_paths: list of input image file paths.
        output_dir: directory for preprocessed images.
        clahe_clip: CLAHE clip limit.
        target_luminance: target mean luminance.
        apply_white_balance: whether to apply gray-world WB.
        only_nighttime: if True, only preprocess images detected as nighttime;
                        daytime images are symlinked unchanged.
        luminance_threshold: threshold for nighttime detection.

    Returns:
        List of output paths (same order as input).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_paths = []
    n_enhanced = 0

    for path_str in image_paths:
        path = Path(path_str)
        out_path = output_dir / path.name

        if out_path.exists():
            output_paths.append(str(out_path))
            continue

        img = cv2.imread(str(path))
        if img is None:
            logger.warning("Could not read image: %s", path)
            output_paths.append(path_str)  # fallback to original
            continue

        if only_nighttime and not is_nighttime_image(img, luminance_threshold):
            # Daytime image — copy as-is
            cv2.imwrite(str(out_path), img)
            output_paths.append(str(out_path))
            continue

        enhanced = preprocess_nighttime(
            img,
            clahe_clip=clahe_clip,
            target_luminance=target_luminance,
            apply_white_balance=apply_white_balance,
        )
        cv2.imwrite(str(out_path), enhanced)
        output_paths.append(str(out_path))
        n_enhanced += 1

    logger.info(
        "Preprocessed %d / %d images (nighttime-enhanced)",
        n_enhanced, len(image_paths),
    )
    return output_paths
