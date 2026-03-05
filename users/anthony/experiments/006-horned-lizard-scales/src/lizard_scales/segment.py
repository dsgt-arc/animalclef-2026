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


def _union_instance_masks(outputs, threshold: float = 0.5) -> np.ndarray | None:
    """Merge per-instance SAM outputs into a single binary mask."""
    masks = []
    for out in outputs:
        if out.get("score", 1.0) >= threshold:
            mask = np.array(out["mask"])
            if mask.ndim == 3:
                mask = mask.any(axis=-1)
            masks.append(mask)

    if not masks:
        return None

    union = masks[0].astype(bool)
    for m in masks[1:]:
        union |= m.astype(bool)
    return union


def generate_masks(
    image_dir: Path,
    output_dir: Path,
    prompts: list[str] | None = None,
    model_id: str = "facebook/sam2.1-hiera-large",
    device: str = "auto",
    max_images: int | None = None,
    overwrite: bool = False,
    score_threshold: float = 0.5,
) -> int:
    """Generate binary segmentation masks for lizard images using SAM.

    Args:
        image_dir: directory containing .jpg images.
        output_dir: directory to save binary mask PNGs.
        prompts: text prompts for SAM (default: ["lizard"]).
        model_id: HuggingFace model ID for SAM.
        device: "auto", "cuda", or "cpu".
        max_images: limit number of images to process.
        overwrite: if False, skip images with existing masks.
        score_threshold: minimum instance score to keep.

    Returns:
        Number of masks saved.
    """
    from transformers import pipeline

    if prompts is None:
        prompts = ["lizard"]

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
        outputs = pipe(image, points_per_batch=64)

        # Get the masks from the output
        if isinstance(outputs, dict) and "masks" in outputs:
            masks = outputs["masks"]
            # Take largest mask (usually the main subject)
            if masks:
                areas = [np.array(m).sum() for m in masks]
                best_idx = np.argmax(areas)
                mask = np.array(masks[best_idx]).astype(bool)
            else:
                mask = np.ones(np.array(image).shape[:2], dtype=bool)
        else:
            mask = np.ones(np.array(image).shape[:2], dtype=bool)

        # Save as binary PNG
        mask_img = Image.fromarray((mask.astype(np.uint8) * 255))
        mask_img.save(mask_path)
        saved += 1

    return saved
