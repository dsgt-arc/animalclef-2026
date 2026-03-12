# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "napari[all]",
#     "scikit-image",
#     "numpy",
# ]
# ///
"""Napari-based scale center annotation with pre-loaded detections.

Usage:
    tar xzf annotation_tiles.tar.gz

    # Annotate with pre-loaded watershed detections (delete bad, add missed)
    uv run annotate_napari.py --n 20

    # Without pre-loaded detections
    uv run annotate_napari.py --n 20 --no-preload

Controls:
    - Click to add a point (scale center)
    - Select point + Delete/Backspace to remove false positives
    - Press 'N' to save current tile and load the next one
    - Press 'Shift+S' to skip current tile (not saved to annotations)
    - Press 'Q' to save current tile and quit
    - Press 'Shift+Q' to quit without saving current tile
    - Already-annotated tiles are skipped (delete annotations.json to restart)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def load_annotations(path: Path) -> dict:
    """Load existing annotations if they exist."""
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def save_annotations(path: Path, annotations: dict) -> None:
    """Save annotations to JSON."""
    with open(path, "w") as f:
        json.dump(annotations, f, indent=2)


def _get_tile_detections(tile: dict, detections_dir: Path) -> list[list[float]]:
    """Get detected scale centers that fall within this tile's bounds.

    Returns list of [x, y] in tile-local coordinates.
    """
    det_path = detections_dir / f"{tile['image_id']}.json"
    if not det_path.exists():
        return []

    with open(det_path) as f:
        det_data = json.load(f)

    x0, y0 = tile["x0"], tile["y0"]
    x1, y1 = tile["x1"], tile["y1"]

    points = []
    for s in det_data["scales"]:
        cx, cy = s["cx"], s["cy"]
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            # Convert to tile-local coordinates
            points.append([cx - x0, cy - y0])

    return points


def run_annotation_session(
    tiles: list[dict],
    tiles_dir: Path,
    annotations: dict,
    output_path: Path,
    done_before: int,
    total: int,
    detections_dir: Path | None = None,
):
    """Run a single napari viewer session that cycles through all tiles."""
    import napari
    from skimage.io import imread

    state = {"idx": 0}

    viewer = napari.Viewer(title="Scale Annotation")

    # Load first tile
    tile = tiles[0]
    tile_path = tiles_dir / tile["tile_name"]
    img = imread(str(tile_path))

    img_layer = viewer.add_image(img, name="tile")
    points_layer = viewer.add_points(name="scale_centers", size=5, face_color="red")

    # Pre-load detections for first tile
    if detections_dir:
        pre_points = _get_tile_detections(tile, detections_dir)
        if pre_points:
            # napari uses [y, x] ordering
            pts = np.array([[p[1], p[0]] for p in pre_points])
            points_layer.data = pts
            print(f"  Pre-loaded {len(pre_points)} detections")

    viewer.layers.selection.active = points_layer
    points_layer.mode = "add"

    label = f"[{done_before + 1}/{total}] {tile['tile_name']}"
    viewer.title = label
    print(f"\n{label} (row={tile['row']}, col={tile['col']})")

    def _save_current():
        """Save the current tile's annotations."""
        tile = tiles[state["idx"]]
        points = points_layer.data.tolist()
        # Convert [y, x] -> [x, y]
        xy_points = [[p[1], p[0]] for p in points]

        annotations[tile["tile_name"]] = {
            "image_id": tile["image_id"],
            "row": tile["row"],
            "col": tile["col"],
            "x0": tile["x0"],
            "y0": tile["y0"],
            "points_tile": xy_points,
            "points_image": [[p[0] + tile["x0"], p[1] + tile["y0"]] for p in xy_points],
            "n_points": len(xy_points),
        }
        save_annotations(output_path, annotations)
        n_done = done_before + state["idx"] + 1
        print(f"  Saved {len(xy_points)} points ({n_done}/{total} annotated)")

    def _load_tile(idx):
        """Load a tile into the viewer."""
        tile = tiles[idx]
        tile_path = tiles_dir / tile["tile_name"]
        img = imread(str(tile_path))

        img_layer.data = img

        # Pre-load detections
        if detections_dir:
            pre_points = _get_tile_detections(tile, detections_dir)
            if pre_points:
                pts = np.array([[p[1], p[0]] for p in pre_points])
                points_layer.data = pts
                print(f"  Pre-loaded {len(pre_points)} detections")
            else:
                points_layer.data = np.empty((0, 2))
        else:
            points_layer.data = np.empty((0, 2))

        points_layer.mode = "add"
        viewer.layers.selection.active = points_layer

        label = f"[{done_before + idx + 1}/{total}] {tile['tile_name']}"
        viewer.title = label
        print(f"\n{label} (row={tile['row']}, col={tile['col']})")

    @viewer.bind_key("n")
    def next_tile(viewer):
        """Save current and advance to next tile."""
        _save_current()
        state["idx"] += 1
        if state["idx"] >= len(tiles):
            print("\nAll tiles done!")
            viewer.close()
            return
        _load_tile(state["idx"])

    @viewer.bind_key("Shift-S")
    def skip_tile(viewer):
        """Skip current tile without saving."""
        tile = tiles[state["idx"]]
        print(f"  Skipped {tile['tile_name']}")
        state["idx"] += 1
        if state["idx"] >= len(tiles):
            print("\nAll tiles done!")
            viewer.close()
            return
        _load_tile(state["idx"])

    @viewer.bind_key("q")
    def quit_session(viewer):
        """Save current tile and quit."""
        _save_current()
        viewer.close()

    @viewer.bind_key("Shift-Q")
    def quit_without_saving(viewer):
        """Quit without saving the current tile."""
        tile = tiles[state["idx"]]
        print(f"  Quit without saving {tile['tile_name']}")
        viewer.close()

    napari.run()

    # If window was closed without N or Q, save current tile anyway
    if tiles[state["idx"]]["tile_name"] not in annotations:
        _save_current()


def main():
    parser = argparse.ArgumentParser(description="Annotate scale centers with napari")
    parser.add_argument(
        "--tiles-dir",
        type=Path,
        default=Path("tiles"),
        help="Directory with tile images",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("tile_metadata.json"),
        help="Tile metadata",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("annotations.json"),
        help="Output annotations",
    )
    parser.add_argument(
        "--detections",
        type=Path,
        default=Path("detections"),
        help="Directory with detection JSONs for pre-loading",
    )
    parser.add_argument(
        "--no-preload", action="store_true", help="Don't pre-load detections"
    )
    parser.add_argument(
        "--image-id", type=str, default=None, help="Only annotate tiles for this image"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for tile ordering"
    )
    parser.add_argument(
        "--n", type=int, default=None, help="Number of tiles to annotate (default: all)"
    )
    args = parser.parse_args()

    with open(args.metadata) as f:
        meta = json.load(f)

    annotations = load_annotations(args.output)

    tiles = meta["tiles"]
    if args.image_id:
        tiles = [t for t in tiles if t["image_id"] == args.image_id]

    # Skip already-annotated tiles
    remaining = [t for t in tiles if t["tile_name"] not in annotations]
    total = len(tiles)
    done = total - len(remaining)

    # Randomize order so annotations sample uniformly across the image
    random.seed(args.seed)
    random.shuffle(remaining)

    if args.n is not None:
        remaining = remaining[: args.n]

    # Check for detections
    det_dir = None if args.no_preload else args.detections
    if det_dir and not det_dir.exists():
        print(f"No detections dir at {det_dir}, starting from scratch")
        det_dir = None
    elif det_dir:
        n_det = len(list(det_dir.glob("*.json")))
        print(f"Pre-loading detections from {det_dir} ({n_det} files)")

    print(
        f"Total tiles: {total}, already annotated: {done}, "
        f"queued: {len(remaining)} (randomized)"
    )
    print(
        "Controls: click=add, select+delete=remove, N=next, Shift+S=skip, Q=save+quit, Shift+Q=quit"
    )

    if not remaining:
        print("All tiles annotated!")
        return

    run_annotation_session(
        remaining, args.tiles_dir, annotations, args.output, done, total, det_dir
    )

    n_annotated = sum(1 for t in tiles if t["tile_name"] in annotations)
    print(f"\nSession complete. {n_annotated}/{total} tiles annotated.")
    print(f"Annotations: {args.output}")
    print(f"Copy back: scp {args.output} pace:<experiment>/artifacts/annotation/")


if __name__ == "__main__":
    main()
