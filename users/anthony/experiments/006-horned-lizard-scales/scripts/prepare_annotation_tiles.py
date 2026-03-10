"""Prepare annotation tiles: crop images into 20x20 grid and package as tarball.

Usage:
    uv run python scripts/prepare_annotation_tiles.py [--images IMG1 IMG2 ...] [--grid 20]

Output:
    artifacts/annotation/annotation_tiles.tar.gz
    artifacts/annotation/tile_metadata.json  (tile coords for reassembly)
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

from PIL import Image


DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
)

# Representative images at p25/p50/p75 of detected scale counts
DEFAULT_IMAGES = [
    "91c2cf1bde574d3c",  # 431 scales (p25)
    "ba3383608e22d7cf",  # 1065 scales (p50)
    "e0055f76f6f0eb20",  # 2080 scales (p75)
]


def crop_tiles(image: Image.Image, image_id: str, grid: int = 20) -> list[dict]:
    """Crop image into grid×grid tiles, return metadata for each tile."""
    w, h = image.size
    tile_w = w / grid
    tile_h = h / grid

    tiles = []
    for row in range(grid):
        for col in range(grid):
            x0 = int(col * tile_w)
            y0 = int(row * tile_h)
            x1 = int((col + 1) * tile_w)
            y1 = int((row + 1) * tile_h)

            tile_img = image.crop((x0, y0, x1, y1))
            tile_name = f"{image_id}_r{row:02d}_c{col:02d}.jpg"

            tiles.append(
                {
                    "tile_name": tile_name,
                    "image_id": image_id,
                    "row": row,
                    "col": col,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "tile_img": tile_img,
                }
            )

    return tiles


def main():
    parser = argparse.ArgumentParser(description="Prepare annotation tiles")
    parser.add_argument(
        "--images", nargs="+", default=DEFAULT_IMAGES, help="Image IDs to tile"
    )
    parser.add_argument(
        "--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="Image directory"
    )
    parser.add_argument("--grid", type=int, default=20, help="Grid size (NxN)")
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
        print(
            f"{image_id}: {image.size[0]}x{image.size[1]} -> {args.grid}x{args.grid} tiles"
        )

        tiles = crop_tiles(image, image_id, args.grid)
        for tile in tiles:
            tile_img = tile.pop("tile_img")
            tile_path = tile_dir / tile["tile_name"]
            tile_img.save(tile_path, quality=95)
            all_metadata.append(tile)

    # Save metadata
    meta_path = output_dir / "tile_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(
            {"grid": args.grid, "images": args.images, "tiles": all_metadata},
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
