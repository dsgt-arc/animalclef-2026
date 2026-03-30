"""Re-pad existing MagicPony data with more background border.

Takes the existing artifacts/magicpony-data/ (256×256 images with minimal padding)
and creates artifacts/magicpony-data-padded/ where the content is shrunk to 170×170
and centered in 256×256 with black border. Updates metadata crop_box_xyxy accordingly.

No SAM re-run needed — just reads existing rgb.png + mask.png and re-pads.

Usage: sbatch jobs/run-prepare-data.sbatch --repad-only
   Or: .venv/bin/python scripts/repad_data.py  (CPU only, no GPU needed)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

CONTENT_SIZE = 170  # shrink content to fit in 170×170
TARGET_SIZE = 256  # final padded size


def repad_sample(src_dir: Path, dst_dir: Path):
    """Re-pad a single sample's rgb.png and mask.png with more border."""
    rgb_path = src_dir / "rgb.png"
    mask_path = src_dir / "mask.png"
    meta_path = src_dir / "metadata.json"

    if not rgb_path.exists() or not mask_path.exists():
        return False

    dst_dir.mkdir(exist_ok=True)

    # Load existing 256×256 images
    rgb = Image.open(rgb_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    # Shrink content to CONTENT_SIZE (preserving aspect ratio within the existing content)
    # The existing images are already 256×256 with some padding.
    # We resize the whole thing to CONTENT_SIZE×CONTENT_SIZE, then re-pad to TARGET_SIZE.
    rgb_small = rgb.resize((CONTENT_SIZE, CONTENT_SIZE), Image.BILINEAR)
    mask_small = mask.resize((CONTENT_SIZE, CONTENT_SIZE), Image.NEAREST)

    # Center on TARGET_SIZE canvas
    x_off = (TARGET_SIZE - CONTENT_SIZE) // 2
    y_off = (TARGET_SIZE - CONTENT_SIZE) // 2

    rgb_padded = Image.new("RGB", (TARGET_SIZE, TARGET_SIZE), (0, 0, 0))
    rgb_padded.paste(rgb_small, (x_off, y_off))

    mask_padded = Image.new("L", (TARGET_SIZE, TARGET_SIZE), 0)
    mask_padded.paste(mask_small, (x_off, y_off))

    rgb_padded.save(dst_dir / "rgb.png")
    mask_padded.save(dst_dir / "mask.png")

    # Update metadata
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)
    else:
        metadata = {"clip_frame_id": src_dir.name, "video_frame_id": 0}

    metadata["crop_box_xyxy"] = [x_off, y_off, x_off + CONTENT_SIZE, y_off + CONTENT_SIZE]
    metadata["video_frame_height"] = TARGET_SIZE
    metadata["video_frame_width"] = TARGET_SIZE

    with open(dst_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return True


def main():
    parser = argparse.ArgumentParser(description="Re-pad existing MagicPony data")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("artifacts/magicpony-data"),
        help="Source data directory",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("artifacts/magicpony-data-padded"),
        help="Destination directory for padded data",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Which split to process (train/test)",
    )
    args = parser.parse_args()

    src_split = args.src / args.split
    dst_split = args.dst / args.split
    dst_split.mkdir(parents=True, exist_ok=True)

    samples = sorted([d for d in src_split.iterdir() if d.is_dir()])
    print(f"Re-padding {len(samples)} samples: {src_split} → {dst_split}")
    print(f"  Content: {CONTENT_SIZE}×{CONTENT_SIZE} in {TARGET_SIZE}×{TARGET_SIZE}")

    n_success = 0
    for sample_dir in tqdm(samples, desc="Re-padding"):
        dst_dir = dst_split / sample_dir.name
        if (dst_dir / "rgb.png").exists():
            n_success += 1
            continue
        if repad_sample(sample_dir, dst_dir):
            n_success += 1

    print(f"Done: {n_success}/{len(samples)} samples")


if __name__ == "__main__":
    main()
