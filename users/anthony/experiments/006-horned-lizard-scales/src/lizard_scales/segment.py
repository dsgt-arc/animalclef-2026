"""Grounded SAM segmentation: GroundingDINO detection + SAM2 box-prompted masks."""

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


def _detect_box(
    detector,
    image: Image.Image,
    candidate_labels: list[str],
    threshold: float = 0.1,
) -> list[float] | None:
    """Run GroundingDINO to get the best bounding box for the lizard.

    Returns [xmin, ymin, xmax, ymax] or None if no detection above threshold.
    """
    results = detector(image, candidate_labels=candidate_labels, threshold=threshold)
    if not results:
        return None

    # Pick highest-confidence detection
    best = max(results, key=lambda r: r["score"])
    box = best["box"]
    return [box["xmin"], box["ymin"], box["xmax"], box["ymax"]]


def _segment_with_box(
    sam_processor,
    sam_model,
    image: Image.Image,
    box: list[float],
    device: str,
) -> np.ndarray:
    """Run SAM2 with a bounding box prompt to get a segmentation mask.

    Returns (H, W) bool mask.
    """
    import torch

    # SAM expects input_boxes as [[[x1, y1, x2, y2]]] (batch of images, each with list of boxes)
    inputs = sam_processor(
        image,
        input_boxes=[[[int(b) for b in box]]],
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = sam_model(**inputs)

    # Post-process to get masks at original resolution
    # The API varies across transformers versions — try both key names
    orig_sizes = inputs.get("original_sizes", inputs.get("original_image_sizes"))
    reshaped_sizes = inputs.get(
        "reshaped_input_sizes", inputs.get("reshaped_image_sizes")
    )

    if orig_sizes is not None and reshaped_sizes is not None:
        masks = sam_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            orig_sizes.cpu(),
            reshaped_sizes.cpu(),
        )
        # masks[0] is shape (num_boxes, num_masks, H, W)
        if outputs.iou_scores is not None:
            best_mask_idx = outputs.iou_scores[0].argmax(dim=-1)[0].item()
        else:
            best_mask_idx = 0
        mask = masks[0][0, best_mask_idx].numpy().astype(bool)
    else:
        # Fallback: threshold pred_masks directly and resize
        pred = outputs.pred_masks[0, 0]  # (num_masks, H, W)
        if outputs.iou_scores is not None:
            best_mask_idx = outputs.iou_scores[0].argmax(dim=-1)[0].item()
        else:
            best_mask_idx = 0
        mask = (pred[best_mask_idx].cpu().sigmoid() > 0.5).numpy()

    return mask


def generate_masks(
    image_dir: Path,
    output_dir: Path,
    model_id: str = "facebook/sam2.1-hiera-small",
    detector_id: str = "IDEA-Research/grounding-dino-base",
    device: str = "auto",
    max_images: int | None = None,
    overwrite: bool = False,
    candidate_labels: list[str] | None = None,
    detection_threshold: float = 0.1,
    **_kwargs,
) -> int:
    """Generate binary segmentation masks using Grounded SAM.

    Step 1: GroundingDINO detects the lizard bounding box.
    Step 2: SAM2 segments within that box.

    Falls back to automatic mask generation (largest mask) if no detection.

    Args:
        image_dir: directory containing .jpg images.
        output_dir: directory to save binary mask PNGs (same size as input).
        model_id: HuggingFace model ID for SAM2.
        detector_id: HuggingFace model ID for GroundingDINO.
        device: "auto", "cuda", or "cpu".
        max_images: limit number of images to process.
        overwrite: if False, skip images with existing masks.
        candidate_labels: text prompts for GroundingDINO detection.
        detection_threshold: minimum confidence for GroundingDINO detection.

    Returns:
        Number of masks saved.
    """
    import torch
    from transformers import AutoModelForMaskGeneration, AutoProcessor, pipeline

    if candidate_labels is None:
        candidate_labels = ["lizard", "horned lizard"]

    device = _resolve_device(device)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load GroundingDINO detector
    detector = pipeline(
        "zero-shot-object-detection",
        model=detector_id,
        device=device,
    )

    # Load SAM2 processor + model for box-prompted segmentation
    sam_processor = AutoProcessor.from_pretrained(model_id)
    sam_model = AutoModelForMaskGeneration.from_pretrained(model_id).to(device)

    image_paths = sorted(image_dir.glob("*.jpg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]

    saved = 0
    n_detected = 0
    n_fallback = 0

    for img_path in tqdm(image_paths, desc="Grounded SAM"):
        mask_path = output_dir / f"{img_path.stem}.png"
        if mask_path.exists() and not overwrite:
            saved += 1
            continue

        image = Image.open(img_path).convert("RGB")
        orig_size = image.size  # (W, H)

        try:
            # Step 1: Detect lizard bounding box
            box = _detect_box(
                detector, image, candidate_labels, threshold=detection_threshold
            )

            if box is not None:
                # Step 2: SAM with box prompt
                mask = _segment_with_box(sam_processor, sam_model, image, box, device)
                n_detected += 1
            else:
                # Fallback: full-image mask (no detection found)
                mask = np.ones((orig_size[1], orig_size[0]), dtype=bool)
                n_fallback += 1

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                # Retry at half resolution
                small = image.resize((orig_size[0] // 2, orig_size[1] // 2))
                box = _detect_box(
                    detector, small, candidate_labels, threshold=detection_threshold
                )
                if box is not None:
                    # Scale box back to original resolution
                    box = [b * 2 for b in box]
                    mask = _segment_with_box(
                        sam_processor, sam_model, image, box, device
                    )
                    n_detected += 1
                else:
                    mask = np.ones((orig_size[1], orig_size[0]), dtype=bool)
                    n_fallback += 1
            else:
                raise

        # Resize mask to original size if needed
        if mask.shape != (orig_size[1], orig_size[0]):
            mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
            mask_img = mask_img.resize(orig_size, Image.NEAREST)
            mask = np.array(mask_img) > 127

        # Save as binary PNG
        out_img = Image.fromarray(mask.astype(np.uint8) * 255)
        out_img.save(mask_path)
        saved += 1

    tqdm.write(f"Detected: {n_detected}, Fallback (no detection): {n_fallback}")
    return saved
