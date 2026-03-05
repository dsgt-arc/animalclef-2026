"""SAM-based lizard segmentation for generating binary masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def _resolve_device(device: str) -> str:
    """Resolve 'auto' to cuda/cpu."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def generate_masks(
    image_dir: Path,
    output_dir: Path,
    model_id: str = "facebook/sam2.1-hiera-small",
    device: str = "auto",
    max_images: int | None = None,
    overwrite: bool = False,
    points_per_batch: int = 32,
) -> int:
    """Generate binary segmentation masks for lizard images using SAM2.

    Uses automatic mask generation (no text prompts), then picks the
    largest mask as the lizard body.

    Args:
        image_dir: directory containing .jpg images.
        output_dir: directory to save binary mask PNGs (same size as input).
        model_id: HuggingFace model ID for SAM2.
        device: "auto", "cuda", or "cpu".
        max_images: limit number of images to process.
        overwrite: if False, skip images with existing masks.
        points_per_batch: points per batch for mask generation (lower = less VRAM).

    Returns:
        Number of masks saved.
    """
    from transformers import pipeline

    device = _resolve_device(device)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = pipeline(
        "mask-generation",
        model=model_id,
        device=device,
    )

    image_paths = sorted(image_dir.glob("*.jpg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]

    saved = 0
    for img_path in tqdm(image_paths, desc="Segmenting"):
        mask_path = output_dir / f"{img_path.stem}.png"
        if mask_path.exists() and not overwrite:
            saved += 1
            continue

        image = Image.open(img_path).convert("RGB")
        orig_size = image.size  # (W, H)

        try:
            outputs = pipe(image, points_per_batch=points_per_batch)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # Retry at half resolution
                import torch

                torch.cuda.empty_cache()
                small = image.resize((orig_size[0] // 2, orig_size[1] // 2))
                outputs = pipe(small, points_per_batch=points_per_batch)
            else:
                raise

        # Extract largest mask
        if isinstance(outputs, dict) and "masks" in outputs and outputs["masks"]:
            masks = outputs["masks"]
            areas = [np.array(m).sum() for m in masks]
            best_idx = int(np.argmax(areas))
            mask = np.array(masks[best_idx]).astype(bool)
        else:
            # Fallback: all-ones mask
            mask = np.ones((orig_size[1], orig_size[0]), dtype=bool)

        # Resize mask back to original image size if needed
        if mask.shape != (orig_size[1], orig_size[0]):
            mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
            mask_img = mask_img.resize(orig_size, Image.NEAREST)
            mask = np.array(mask_img) > 127

        # Save as binary PNG
        out_img = Image.fromarray(mask.astype(np.uint8) * 255)
        out_img.save(mask_path)
        saved += 1

    return saved
