"""Prepare annotation tiles: crop images into NxN grid and package as tarball.

Tiles are cropped from resolution-normalized images (--target-width), so annotators
see scales at the same pixel size the model trains on. Each tile includes surrounding
context with a red box marking the annotation region.

Usage:
    uv run python scripts/prepare_annotation_tiles.py [--images IMG1 IMG2 ...] [--grid 10]

Output:
    artifacts/annotation/annotation_tiles.tar.gz
    artifacts/annotation/tile_metadata.json  (tile coords for reassembly)
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

from PIL import Image, ImageDraw


DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
)

# Representative images at p25/p50/p75 of detected scale counts
DEFAULT_IMAGES = [
    "91c2cf1bde574d3c",  # 431 scales (p25)
    "ba3383608e22d7cf",  # 1065 scales (p50)
    "e0055f76f6f0eb20",  # 2080 scales (p75)
]

# Context padding around each tile (pixels in normalized image)
CONTEXT_PAD = 64


def crop_tiles(
    image: Image.Image,
    image_id: str,
    grid: int = 10,
    orig_w: int | None = None,
    orig_h: int | None = None,
) -> list[dict]:
    """Crop image into grid×grid tiles with context, return metadata for each tile.

    Each tile PNG shows the annotation region plus CONTEXT_PAD pixels of surrounding
    context. A red border marks the annotation region boundary. Metadata records both
    the annotation bounds (in original image coords) and the context bounds.

    Args:
        image: Resolution-normalized PIL image.
        image_id: Image identifier.
        grid: Grid divisions per axis.
        orig_w: Original image width (before normalization), for coordinate mapping.
        orig_h: Original image height (before normalization), for coordinate mapping.
    """
    norm_w, norm_h = image.size
    tile_w = norm_w / grid
    tile_h = norm_h / grid

    # Scale factor from normalized -> original coords
    scale = orig_w / norm_w if orig_w else 1.0

    tiles = []
    for row in range(grid):
        for col in range(grid):
            # Annotation region in normalized coords
            ax0 = int(col * tile_w)
            ay0 = int(row * tile_h)
            ax1 = int((col + 1) * tile_w)
            ay1 = int((row + 1) * tile_h)

            # Context region (clamped to image bounds)
            cx0 = max(0, ax0 - CONTEXT_PAD)
            cy0 = max(0, ay0 - CONTEXT_PAD)
            cx1 = min(norm_w, ax1 + CONTEXT_PAD)
            cy1 = min(norm_h, ay1 + CONTEXT_PAD)

            # Crop with context
            tile_img = image.crop((cx0, cy0, cx1, cy1)).copy()

            # Draw red border around annotation region (relative to context crop)
            draw = ImageDraw.Draw(tile_img)
            box_x0 = ax0 - cx0
            box_y0 = ay0 - cy0
            box_x1 = ax1 - cx0
            box_y1 = ay1 - cy0
            for offset in range(2):  # 2px thick border
                draw.rectangle(
                    [
                        box_x0 - offset,
                        box_y0 - offset,
                        box_x1 + offset,
                        box_y1 + offset,
                    ],
                    outline="red",
                )

            tile_name = f"{image_id}_r{row:02d}_c{col:02d}.jpg"

            # Annotation bounds in ORIGINAL image coords (for training pipeline)
            tiles.append(
                {
                    "tile_name": tile_name,
                    "image_id": image_id,
                    "row": row,
                    "col": col,
                    "x0": int(ax0 * scale),
                    "y0": int(ay0 * scale),
                    "x1": int(ax1 * scale),
                    "y1": int(ay1 * scale),
                    # Context bounds in normalized coords (for the annotator)
                    "context_x0": cx0,
                    "context_y0": cy0,
                    "ann_offset_x": ax0 - cx0,
                    "ann_offset_y": ay0 - cy0,
                    "ann_w": ax1 - ax0,
                    "ann_h": ay1 - ay0,
                    "norm_scale": scale,
                    "tile_img": tile_img,
                }
            )

    return tiles


def _pick_densest_tiles(
    tiles: list[dict],
    image_id: str,
    detection_dir: Path,
    target_width: int,
    orig_w: int,
    n: int,
) -> list[dict]:
    """Pick the N tiles with the highest detection density."""
    import numpy as np

    det_path = detection_dir / f"{image_id}.json"
    if not det_path.exists():
        return tiles[:n]

    with open(det_path) as f:
        det = json.load(f)
    scales = det.get("scales", [])
    if not scales:
        return tiles[:n]

    det_pts = np.array([[s["cx"], s["cy"]] for s in scales])

    tile_counts = []
    for tile in tiles:
        x0, y0, x1, y1 = tile["x0"], tile["y0"], tile["x1"], tile["y1"]
        in_tile = (
            (det_pts[:, 0] >= x0)
            & (det_pts[:, 0] < x1)
            & (det_pts[:, 1] >= y0)
            & (det_pts[:, 1] < y1)
        )
        tile_counts.append(in_tile.sum())

    ranked = sorted(range(len(tiles)), key=lambda i: -tile_counts[i])
    return [tiles[i] for i in ranked[:n]]


def main():
    parser = argparse.ArgumentParser(description="Prepare annotation tiles")
    parser.add_argument(
        "--images", nargs="+", default=DEFAULT_IMAGES, help="Image IDs to tile"
    )
    parser.add_argument(
        "--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="Image directory"
    )
    parser.add_argument("--grid", type=int, default=10, help="Grid size (NxN)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/annotation"),
        help="Output dir",
    )
    parser.add_argument(
        "--detection-dir",
        type=Path,
        default=Path("artifacts/detections"),
        help="Detection JSONs to include for pre-annotation",
    )
    parser.add_argument(
        "--target-width",
        type=int,
        default=1500,
        help="Normalize images to this width before tiling (0 = no normalization)",
    )
    parser.add_argument(
        "--tiles-per-image",
        type=int,
        default=0,
        help="Keep only N densest tiles per image (0 = keep all)",
    )
    args = parser.parse_args()

    image_dir = args.image_dir.expanduser()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metadata = []
    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(exist_ok=True)

    for image_id in args.images:
        img_path = image_dir / f"{image_id}.jpg"
        if not img_path.exists():
            print(f"Warning: {img_path} not found, skipping")
            continue

        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size

        # Resolution normalization
        if args.target_width > 0:
            scale = args.target_width / orig_w
            new_w = args.target_width
            new_h = int(orig_h * scale)
            image = image.resize((new_w, new_h), Image.BILINEAR)
            print(
                f"{image_id}: {orig_w}x{orig_h} -> {new_w}x{new_h} (normalized) "
                f"-> {args.grid}x{args.grid} tiles"
            )
        else:
            print(f"{image_id}: {orig_w}x{orig_h} -> {args.grid}x{args.grid} tiles")

        tiles = crop_tiles(image, image_id, args.grid, orig_w, orig_h)
        if args.tiles_per_image > 0:
            tiles = _pick_densest_tiles(
                tiles,
                image_id,
                args.detection_dir,
                args.target_width,
                orig_w,
                args.tiles_per_image,
            )
        for tile in tiles:
            tile_img = tile.pop("tile_img")
            tile_path = tile_dir / tile["tile_name"]
            tile_img.save(tile_path, quality=95)
            all_metadata.append(tile)

    # Save metadata
    meta_path = output_dir / "tile_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(
            {
                "grid": args.grid,
                "images": args.images,
                "target_width": args.target_width,
                "context_pad": CONTEXT_PAD,
                "tiles": all_metadata,
            },
            f,
            indent=2,
        )

    # Copy detection JSONs for pre-annotation
    det_dir = output_dir / "detections"
    det_dir.mkdir(exist_ok=True)
    n_dets = 0
    if args.detection_dir.exists():
        for image_id in args.images:
            src = args.detection_dir / f"{image_id}.json"
            if src.exists():
                import shutil

                shutil.copy2(src, det_dir / src.name)
                n_dets += 1
        print(f"Included {n_dets} detection files for pre-annotation")

    # Package as tarball (include scripts + detections)
    tar_path = output_dir / "annotation_tiles.tar.gz"
    script_dir = Path(__file__).parent
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(tile_dir, arcname="tiles")
        tar.add(meta_path, arcname="tile_metadata.json")
        tar.add(script_dir / "annotate_napari.py", arcname="annotate_napari.py")
        tar.add(
            script_dir / "evaluate_annotations.py", arcname="evaluate_annotations.py"
        )
        if n_dets > 0:
            tar.add(det_dir, arcname="detections")

    n_tiles = len(all_metadata)
    print(f"\nCreated {n_tiles} tiles from {len(args.images)} images")
    print(f"Tarball: {tar_path} ({tar_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"Metadata: {meta_path}")
    print(f"\nNext: scp {tar_path} to local machine, then run annotate_napari.py")


if __name__ == "__main__":
    main()
