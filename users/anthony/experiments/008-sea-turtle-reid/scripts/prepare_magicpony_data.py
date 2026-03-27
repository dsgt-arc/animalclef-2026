"""Prepare SeaTurtleID2022 images for MagicPony training.

For each turtle head crop:
1. Generate SAM mask (automatic, largest component)
2. Resize + pad to 256x256
3. Save in MagicPony ImageDataset format:
   sample_dir/rgb.png, mask.png, metadata.json

Usage (via sbatch, needs GPU for SAM):
    uv run python scripts/prepare_magicpony_data.py \
        --output-dir artifacts/magicpony-data \
        --max-images 100  # for smoke test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

TRAIN_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/SeaTurtleID2022/train"
).expanduser()
TEST_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/SeaTurtleID2022/test"
).expanduser()
TARGET_SIZE = 256
CONTENT_SIZE = 170  # image content fits in 170×170 (padded images for silhouette signal)


def generate_sam_mask(image: np.ndarray, predictor, sam_transform) -> np.ndarray:
    """Generate binary mask using SAM with center point prompt.

    Uses a point prompt at the image center (turtle head is the main subject).
    Returns binary mask as uint8 (0 or 255).
    """
    h, w = image.shape[:2]
    # Point prompt at center — turtle head is the subject
    input_point = np.array([[w // 2, h // 2]])
    input_label = np.array([1])  # foreground

    predictor.set_image(image)
    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True,
    )
    # Pick highest-scoring mask
    best_idx = scores.argmax()
    mask = masks[best_idx]
    return (mask * 255).astype(np.uint8)


def resize_and_pad(
    image: Image.Image, content_size: int, target_size: int
) -> tuple[Image.Image, int, int, int, int]:
    """Resize to fit in content_size, then center-pad to target_size.

    Returns (padded_image, x_offset, y_offset, resized_w, resized_h).
    The offsets define where the real content sits within the padded image.
    """
    w, h = image.size
    scale = content_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    image = image.resize((new_w, new_h), Image.BILINEAR)

    padded = Image.new(image.mode, (target_size, target_size), 0)
    x_off = (target_size - new_w) // 2
    y_off = (target_size - new_h) // 2
    padded.paste(image, (x_off, y_off))
    return padded, x_off, y_off, new_w, new_h


def resize_and_pad_mask(mask: Image.Image, content_size: int, target_size: int) -> Image.Image:
    """Same as resize_and_pad but with NEAREST interpolation for masks."""
    w, h = mask.size
    scale = content_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    mask = mask.resize((new_w, new_h), Image.NEAREST)

    padded = Image.new("L", (target_size, target_size), 0)
    x_off = (target_size - new_w) // 2
    y_off = (target_size - new_h) // 2
    padded.paste(mask, (x_off, y_off))
    return padded


def process_split(
    image_dir: Path,
    output_dir: Path,
    predictor,
    sam_transform,
    max_images: int | None = None,
    is_train: bool = True,
    shard_idx: int = 0,
    num_shards: int = 1,
):
    """Process all images in a directory into MagicPony format."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if is_train:
        # Train: identity/image.JPG structure
        image_paths = []
        for id_dir in sorted(image_dir.iterdir()):
            if not id_dir.is_dir():
                continue
            for p in sorted(id_dir.glob("*.JPG")) + sorted(id_dir.glob("*.jpg")):
                image_paths.append((id_dir.name, p))
    else:
        # Test: flat directory
        image_paths = [
            ("unknown", p)
            for p in sorted(image_dir.glob("*.JPG")) + sorted(image_dir.glob("*.jpg"))
        ]

    if max_images is not None:
        image_paths = image_paths[:max_images]

    # Shard: split image_paths into num_shards chunks, process only shard_idx
    if num_shards > 1:
        chunk_size = (len(image_paths) + num_shards - 1) // num_shards
        start = shard_idx * chunk_size
        end = min(start + chunk_size, len(image_paths))
        print(f"  Shard {shard_idx}/{num_shards}: images {start}-{end} of {len(image_paths)}")
        image_paths = image_paths[start:end]

    n_success = 0
    n_skip = 0
    mask_coverages = []

    n_skipped_existing = 0
    for identity, img_path in tqdm(image_paths, desc=f"{'Train' if is_train else 'Test'}"):
        sample_name = f"{identity}_{img_path.stem}"
        sample_dir = output_dir / sample_name

        # Skip if already processed
        if (sample_dir / "rgb.png").exists() and (sample_dir / "mask.png").exists():
            n_skipped_existing += 1
            continue

        sample_dir.mkdir(exist_ok=True)

        # Load image
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        img_np = np.array(img)

        # Generate SAM mask
        try:
            mask_np = generate_sam_mask(img_np, predictor, sam_transform)
        except Exception as e:
            print(f"  SAM failed on {img_path.name}: {e}")
            n_skip += 1
            continue

        mask_coverage = mask_np.sum() / (255 * mask_np.size)
        mask_coverages.append(mask_coverage)

        # Skip if mask is degenerate (< 5% or 100% of image)
        if mask_coverage < 0.05 or mask_coverage > 0.995:
            n_skip += 1
            continue

        mask_pil = Image.fromarray(mask_np, mode="L")

        # Resize + pad: content fits in CONTENT_SIZE, padded to TARGET_SIZE
        rgb_resized, x_off, y_off, new_w, new_h = resize_and_pad(img, CONTENT_SIZE, TARGET_SIZE)
        mask_resized = resize_and_pad_mask(mask_pil, CONTENT_SIZE, TARGET_SIZE)

        # Save
        rgb_resized.save(sample_dir / "rgb.png")
        mask_resized.save(sample_dir / "mask.png")

        # Metadata (MagicPony ImageDataset format)
        # crop_box_xyxy tells get_valid_mask where the real content is
        # within the padded TARGET_SIZE×TARGET_SIZE canvas
        metadata = {
            "clip_frame_id": sample_name,
            "crop_box_xyxy": [x_off, y_off, x_off + new_w, y_off + new_h],
            "video_frame_height": TARGET_SIZE,
            "video_frame_width": TARGET_SIZE,
            "video_frame_id": 0,
            # Extra fields for our use
            "identity": identity,
            "original_path": str(img_path),
            "mask_coverage": float(mask_coverage),
        }
        with open(sample_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        n_success += 1

    coverages = np.array(mask_coverages) if mask_coverages else np.array([0])
    print(
        f"  Processed: {n_success} success, {n_skip} skipped, {n_skipped_existing} already existed"
    )
    print(
        f"  Mask coverage: min={coverages.min():.2f} "
        f"median={np.median(coverages):.2f} max={coverages.max():.2f}"
    )
    return n_success


def main():
    parser = argparse.ArgumentParser(description="Prepare MagicPony data from SeaTurtleID2022")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/magicpony-data"),
        help="Output directory",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limit images per split (for smoke test)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-test", action="store_true", help="Skip test set processing")
    parser.add_argument(
        "--shard",
        type=int,
        default=0,
        help="Shard index (0-based) for array jobs",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards for array jobs",
    )
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load SAM via HuggingFace transformers
    print("Loading SAM model (facebook/sam-vit-base)...")
    from transformers import SamModel, SamProcessor

    sam_model = SamModel.from_pretrained("facebook/sam-vit-base").to(device)
    sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")

    class SAMPredictor:
        def __init__(self, model, processor, device):
            self.model = model
            self.processor = processor
            self.device = device
            self._image = None

        def set_image(self, image):
            self._image = image

        def predict(self, point_coords, point_labels, multimask_output=True):
            inputs = self.processor(
                self._image,
                input_points=[point_coords.tolist()],
                input_labels=[point_labels.tolist()],
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            masks = (
                self.processor.image_processor.post_process_masks(
                    outputs.pred_masks.cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu(),
                )[0]
                .squeeze(0)
                .numpy()
            )
            scores = outputs.iou_scores.cpu().squeeze(0).numpy()
            return masks, scores, None

    predictor = SAMPredictor(sam_model, sam_processor, device)
    sam_transform = None

    # Process train
    print("\n=== Processing train set ===")
    n_train = process_split(
        TRAIN_DIR,
        args.output_dir / "train",
        predictor,
        sam_transform,
        max_images=args.max_images,
        is_train=True,
        shard_idx=args.shard,
        num_shards=args.num_shards,
    )

    # Process test (no sharding — small enough to run in one go)
    if not args.skip_test:
        print("\n=== Processing test set ===")
        n_test = process_split(
            TEST_DIR,
            args.output_dir / "test",
            predictor,
            sam_transform,
            max_images=args.max_images,
            is_train=False,
        )
    else:
        n_test = 0

    print(f"\nDone. Train: {n_train}, Test: {n_test}")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
