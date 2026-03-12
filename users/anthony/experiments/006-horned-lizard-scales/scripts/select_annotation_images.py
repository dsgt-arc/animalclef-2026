"""Select images for annotation based on model detection analysis.

Analyzes per-tile detection density and consistency to pick a diverse set of
images that maximizes annotation value: easy images for foundational coverage
(quick to verify) and hard/uncertain images for maximum learning signal.

Usage:
    uv run python scripts/select_annotation_images.py \
        --detection-dir artifacts/detections-round-02 \
        --n-easy 2 --n-hard 3 --n-edge 2

    # Then prepare tiles:
    uv run python scripts/prepare_annotation_tiles.py \
        --images <output image IDs> --target-width 1500 --detection-dir ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
)


def analyze_images(
    detection_dir: Path,
    image_dir: Path,
    mask_dir: Path,
    already_annotated: set[str],
    grid: int = 10,
    target_width: int = 1500,
) -> list[dict]:
    """Analyze all unannotated images for annotation selection.

    Returns per-image stats including tile-level detection density and consistency.
    """
    stats = []

    for det_path in sorted(detection_dir.glob("*.json")):
        iid = det_path.stem
        if iid in already_annotated:
            continue

        with open(det_path) as f:
            det = json.load(f)

        img_path = image_dir / f"{iid}.jpg"
        if not img_path.exists():
            continue
        img = Image.open(img_path)
        orig_w, orig_h = img.size
        scale = target_width / orig_w
        norm_w = target_width
        norm_h = int(orig_h * scale)

        # Mask coverage
        mask_path = mask_dir / f"{iid}.png"
        if mask_path.exists():
            mask = np.array(Image.open(mask_path).convert("L")) > 127
            mask_frac = float(mask.sum() / mask.size)
        else:
            mask_frac = 0.0

        # Per-tile detection counts in normalized coords
        tile_w = norm_w / grid
        tile_h = norm_h / grid
        scales = det.get("scales", [])
        inv_scale = 1.0 / (orig_w / target_width)

        det_pts = (
            np.array([[s["cx"] * inv_scale, s["cy"] * inv_scale] for s in scales])
            if scales
            else np.empty((0, 2))
        )

        tile_counts = np.zeros((grid, grid))
        for row in range(grid):
            for col in range(grid):
                x0 = col * tile_w
                y0 = row * tile_h
                x1 = (col + 1) * tile_w
                y1 = (row + 1) * tile_h
                if len(det_pts) > 0:
                    in_tile = (
                        (det_pts[:, 0] >= x0)
                        & (det_pts[:, 0] < x1)
                        & (det_pts[:, 1] >= y0)
                        & (det_pts[:, 1] < y1)
                    )
                    tile_counts[row, col] = in_tile.sum()

        n_scales = len(scales)
        active_tiles = tile_counts[tile_counts > 5]
        n_tiles_active = len(active_tiles)
        mean_tile = float(active_tiles.mean()) if n_tiles_active > 0 else 0
        cv_tile = float(active_tiles.std() / mean_tile) if mean_tile > 0 else 0

        stats.append(
            {
                "iid": iid,
                "orig_w": orig_w,
                "n_scales": n_scales,
                "n_tiles_active": n_tiles_active,
                "max_tile": int(tile_counts.max()),
                "mean_tile": mean_tile,
                "cv_tile": cv_tile,
                "mask_frac": mask_frac,
            }
        )

    return stats


def pick_diverse(candidates: list[dict], n: int) -> list[dict]:
    """Pick n candidates spread across the resolution range."""
    if len(candidates) <= n:
        return candidates
    candidates = sorted(candidates, key=lambda x: x["orig_w"])
    indices = [int(len(candidates) * (i + 0.5) / n) for i in range(n)]
    return [candidates[i] for i in indices]


def select_images(
    stats: list[dict],
    n_easy: int = 2,
    n_hard: int = 3,
    n_edge: int = 2,
) -> list[tuple[dict, str]]:
    """Select images for annotation.

    Categories:
    - EASY: High scale count, low CV — model is confident and consistent.
      Quick to verify, builds foundational distributional coverage.
    - HARD: Medium scale count, high CV — model is uncertain/inconsistent.
      Maximum learning signal per annotation minute.
    - EDGE: Very few scales — boundary cases (bad mask, non-standard pose, tiny image).
      Prevents the model from being overconfident.

    Returns list of (stats_dict, category_label).
    """
    easy = sorted(
        [s for s in stats if s["n_scales"] > 800 and s["cv_tile"] < 0.5],
        key=lambda x: x["cv_tile"],
    )
    hard = sorted(
        [s for s in stats if 200 < s["n_scales"] < 800 and s["cv_tile"] > 0.4],
        key=lambda x: -x["cv_tile"],
    )
    edge = sorted(
        [s for s in stats if s["n_scales"] < 200],
        key=lambda x: x["n_scales"],
    )

    selected = []
    for s in pick_diverse(easy, n_easy):
        selected.append((s, "easy"))
    for s in pick_diverse(hard, n_hard):
        selected.append((s, "hard"))
    for s in pick_diverse(edge[:10], n_edge):
        selected.append((s, "edge"))

    return selected


def get_already_annotated(*annotation_paths: Path) -> set[str]:
    """Collect image IDs from existing annotation files."""
    ids = set()
    for p in annotation_paths:
        if p.exists():
            with open(p) as f:
                ann = json.load(f)
            for v in ann.values():
                ids.add(v["image_id"])
    return ids


def main():
    parser = argparse.ArgumentParser(description="Select images for annotation")
    parser.add_argument(
        "--detection-dir",
        type=Path,
        default=Path("artifacts/detections-round-02"),
        help="Detection JSONs from model",
    )
    parser.add_argument(
        "--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="Image directory"
    )
    parser.add_argument(
        "--mask-dir", type=Path, default=Path("artifacts/masks"), help="Mask directory"
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        nargs="*",
        default=[
            Path("artifacts/annotation/annotations-merged.json"),
        ],
        help="Existing annotation files to exclude",
    )
    parser.add_argument("--grid", type=int, default=10, help="Grid size")
    parser.add_argument(
        "--target-width", type=int, default=1500, help="Normalization width"
    )
    parser.add_argument("--n-easy", type=int, default=2, help="Easy images to select")
    parser.add_argument("--n-hard", type=int, default=3, help="Hard images to select")
    parser.add_argument("--n-edge", type=int, default=2, help="Edge images to select")
    args = parser.parse_args()

    image_dir = args.image_dir.expanduser()
    already = get_already_annotated(*args.annotations)
    print(f"Already annotated: {len(already)} images")

    stats = analyze_images(
        args.detection_dir,
        image_dir,
        args.mask_dir,
        already,
        args.grid,
        args.target_width,
    )
    print(f"Analyzed: {len(stats)} unannotated images")

    # Show distribution
    n_scales_arr = [s["n_scales"] for s in stats]
    print("\nDetection count distribution:")
    print(
        f"  P10={np.percentile(n_scales_arr, 10):.0f}  "
        f"P25={np.percentile(n_scales_arr, 25):.0f}  "
        f"P50={np.percentile(n_scales_arr, 50):.0f}  "
        f"P75={np.percentile(n_scales_arr, 75):.0f}  "
        f"P90={np.percentile(n_scales_arr, 90):.0f}"
    )

    # Category counts
    easy_n = sum(1 for s in stats if s["n_scales"] > 800 and s["cv_tile"] < 0.5)
    hard_n = sum(1 for s in stats if 200 < s["n_scales"] < 800 and s["cv_tile"] > 0.4)
    edge_n = sum(1 for s in stats if s["n_scales"] < 200)
    print(f"\nCategories: {easy_n} easy, {hard_n} hard, {edge_n} edge")

    selected = select_images(stats, args.n_easy, args.n_hard, args.n_edge)

    print(f"\n{'=' * 75}")
    print(f"Selected {len(selected)} images:")
    print(
        f"{'image_id':>20} {'cat':>5} {'width':>6} {'scales':>7} {'CV':>5} {'active':>7}"
    )
    print(f"{'-' * 20} {'-' * 5} {'-' * 6} {'-' * 7} {'-' * 5} {'-' * 7}")
    for s, cat in selected:
        print(
            f"{s['iid']:>20} {cat:>5} {s['orig_w']:>6} "
            f"{s['n_scales']:>7} {s['cv_tile']:>5.2f} {s['n_tiles_active']:>7}"
        )

    ids = [s["iid"] for s, _ in selected]
    print("\nImage IDs for --images flag:")
    print(" ".join(ids))

    print("\nPrepare tiles command:")
    print(
        f"uv run python scripts/prepare_annotation_tiles.py "
        f"--images {' '.join(ids)} --grid {args.grid} "
        f"--output-dir artifacts/annotation-round-04 "
        f"--detection-dir {args.detection_dir} "
        f"--target-width {args.target_width}"
    )


if __name__ == "__main__":
    main()
