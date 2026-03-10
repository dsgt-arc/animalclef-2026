"""Evaluate detections against ground truth annotations.

Usage:
    uv run python scripts/evaluate_annotations.py \
        --annotations artifacts/annotation/annotations.json \
        --detections artifacts/detections/

    # Parameter sweep (re-runs detection with different settings)
    uv run python scripts/evaluate_annotations.py \
        --annotations artifacts/annotation/annotations.json \
        --sweep --image-dir ~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test

Only evaluates detections INSIDE annotated tile regions, so unannotated
areas don't inflate false positives.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def match_detections(
    gt_points: np.ndarray,
    det_points: np.ndarray,
    radius: float,
) -> dict:
    """Match detected points to ground truth within radius tolerance.

    Returns dict with tp, fp, fn, precision, recall, f1.
    """
    if len(gt_points) == 0 and len(det_points) == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    if len(gt_points) == 0:
        return {
            "tp": 0,
            "fp": len(det_points),
            "fn": 0,
            "precision": 0.0,
            "recall": 1.0,
            "f1": 0.0,
        }
    if len(det_points) == 0:
        return {
            "tp": 0,
            "fp": 0,
            "fn": len(gt_points),
            "precision": 1.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    # Build KDTree on ground truth
    gt_tree = cKDTree(gt_points)

    # For each detection, find nearest GT point
    dists, indices = gt_tree.query(det_points)

    # Greedy matching: assign detections to GT, closest first
    order = np.argsort(dists)
    matched_gt = set()

    tp = 0
    for det_idx in order:
        gt_idx = indices[det_idx]
        if dists[det_idx] <= radius and gt_idx not in matched_gt:
            matched_gt.add(gt_idx)
            tp += 1

    fp = len(det_points) - tp
    fn = len(gt_points) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _get_annotated_tile_regions(annotations: dict, image_id: str) -> list[dict]:
    """Get list of annotated tile bounding boxes for an image."""
    regions = []
    for tile_data in annotations.values():
        if tile_data["image_id"] == image_id:
            regions.append(
                {
                    "x0": tile_data["x0"],
                    "y0": tile_data["y0"],
                    "x1": tile_data["x0"]
                    + (tile_data.get("x1", tile_data["x0"] + 999) - tile_data["x0"]),
                    "y1": tile_data["y0"]
                    + (tile_data.get("y1", tile_data["y0"] + 999) - tile_data["y0"]),
                }
            )
    return regions


def _point_in_any_region(x: float, y: float, regions: list[dict]) -> bool:
    """Check if point (x, y) falls inside any annotated tile region."""
    for r in regions:
        if r["x0"] <= x <= r["x1"] and r["y0"] <= y <= r["y1"]:
            return True
    return False


def _filter_detections_to_annotated_tiles(
    det_points: np.ndarray,
    annotations: dict,
    image_id: str,
    tile_metadata: dict | None = None,
) -> np.ndarray:
    """Keep only detections that fall inside annotated tile regions."""
    if len(det_points) == 0:
        return det_points

    # Get tile bounds from metadata if available, else estimate from annotations
    regions = []
    if tile_metadata:
        annotated_tiles = {
            (d["row"], d["col"])
            for d in annotations.values()
            if d["image_id"] == image_id
        }
        for tile in tile_metadata["tiles"]:
            if (
                tile["image_id"] == image_id
                and (tile["row"], tile["col"]) in annotated_tiles
            ):
                regions.append(
                    {
                        "x0": tile["x0"],
                        "y0": tile["y0"],
                        "x1": tile["x1"],
                        "y1": tile["y1"],
                    }
                )
    else:
        # Fallback: estimate tile size from annotation offsets
        for tile_data in annotations.values():
            if tile_data["image_id"] == image_id:
                # Guess tile size from points spread or use a default
                regions.append(
                    {
                        "x0": tile_data["x0"],
                        "y0": tile_data["y0"],
                        "x1": tile_data["x0"] + 300,
                        "y1": tile_data["y0"] + 300,
                    }
                )

    if not regions:
        return det_points

    mask = np.array([_point_in_any_region(p[0], p[1], regions) for p in det_points])
    return det_points[mask]


def evaluate_image(
    image_id: str,
    annotations: dict,
    detection_path: Path,
    match_radius: float,
    tile_metadata: dict | None = None,
) -> dict | None:
    """Evaluate detections for one image against annotations.

    Only scores detections inside annotated tile regions.
    """
    if not detection_path.exists():
        return None

    # Collect GT points (only from tiles with actual points OR explicitly empty)
    gt_points = []
    has_tiles = False
    for tile_data in annotations.values():
        if tile_data["image_id"] == image_id:
            has_tiles = True
            gt_points.extend(tile_data["points_image"])

    if not has_tiles:
        return None

    gt_points = np.array(gt_points) if gt_points else np.empty((0, 2))

    # Load detections and filter to annotated tile regions only
    with open(detection_path) as f:
        det_data = json.load(f)

    all_det = np.array([[s["cx"], s["cy"]] for s in det_data["scales"]])
    det_points = _filter_detections_to_annotated_tiles(
        all_det, annotations, image_id, tile_metadata
    )

    result = match_detections(gt_points, det_points, match_radius)
    result["image_id"] = image_id
    result["n_gt"] = len(gt_points)
    result["n_det"] = len(det_points)
    result["n_det_total"] = len(all_det)

    return result


def evaluate_from_detections(
    annotations: dict,
    detection_dir: Path,
    match_radius: float,
    tile_metadata: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Evaluate all annotated images against saved detection JSONs."""
    image_ids = sorted(set(t["image_id"] for t in annotations.values()))

    results = []
    for image_id in image_ids:
        det_path = detection_dir / f"{image_id}.json"
        result = evaluate_image(
            image_id, annotations, det_path, match_radius, tile_metadata
        )
        if result:
            results.append(result)
            if verbose:
                print(
                    f"  {image_id}: P={result['precision']:.2f} R={result['recall']:.2f} "
                    f"F1={result['f1']:.2f} (GT={result['n_gt']}, Det={result['n_det']}"
                    f"/{result['n_det_total']}, TP={result['tp']}, FP={result['fp']}, FN={result['fn']})"
                )

    return _aggregate(results)


def evaluate_from_images(
    annotations: dict,
    image_dir: Path,
    mask_dir: Path | None,
    match_radius: float,
    tile_metadata: dict | None,
    min_area: float,
    max_area: float,
    min_distance: int,
    area_ratio_max: float = 2.0,
    tile_size: int = 512,
    tile_overlap: int = 64,
) -> dict:
    """Run detection on annotated images and evaluate in one step."""
    from PIL import Image as PILImage

    from lizard_scales.cli import _load_mask, _process_image

    image_ids = sorted(set(t["image_id"] for t in annotations.values()))

    results = []
    for image_id in image_ids:
        img_path = image_dir / f"{image_id}.jpg"
        if not img_path.exists():
            continue

        image = np.array(PILImage.open(img_path).convert("RGB"))
        mask = _load_mask(mask_dir, image_id, image.shape[:2]) if mask_dir else None

        _, _, lattice_dets, _ = _process_image(
            image,
            image_id,
            mask,
            min_area,
            max_area,
            min_distance,
            area_ratio_max,
            tile_size,
            tile_overlap,
        )

        # Collect GT
        gt_points = []
        for tile_data in annotations.values():
            if tile_data["image_id"] == image_id:
                gt_points.extend(tile_data["points_image"])

        gt_points = np.array(gt_points) if gt_points else np.empty((0, 2))

        # Filter detections to annotated regions
        all_det = (
            np.array([[d.cx, d.cy] for d in lattice_dets])
            if lattice_dets
            else np.empty((0, 2))
        )
        det_points = _filter_detections_to_annotated_tiles(
            all_det, annotations, image_id, tile_metadata
        )

        result = match_detections(gt_points, det_points, match_radius)
        result["image_id"] = image_id
        result["n_gt"] = len(gt_points)
        result["n_det"] = len(det_points)
        result["n_det_total"] = len(all_det)
        results.append(result)

    return _aggregate(results)


def _aggregate(results: list[dict]) -> dict:
    """Compute aggregate metrics from per-image results."""
    if not results:
        return {"f1": 0, "precision": 0, "recall": 0, "results": []}

    total_tp = sum(r["tp"] for r in results)
    total_fp = sum(r["fp"] for r in results)
    total_fn = sum(r["fn"] for r in results)
    total_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    total_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    total_f1 = (
        2 * total_p * total_r / (total_p + total_r) if (total_p + total_r) > 0 else 0
    )

    return {
        "f1": total_f1,
        "precision": total_p,
        "recall": total_r,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "results": results,
    }


def run_sweep(
    annotations: dict,
    image_dir: Path,
    mask_dir: Path | None,
    tile_metadata: dict | None,
):
    """Sweep detection parameters and match radii, print results table."""
    print("=== Parameter Sweep ===")
    print(
        f"{'min_dist':>8} {'min_area':>8} {'max_area':>8} {'radius':>6} | "
        f"{'P':>5} {'R':>5} {'F1':>5} | {'TP':>4} {'FP':>4} {'FN':>4}"
    )
    print("-" * 80)

    best_f1 = 0
    best_params = {}

    for min_distance in [5, 8, 10, 15, 20]:
        for min_area in [20, 50, 100, 200, 500]:
            for max_area in [2000, 5000]:
                for match_radius in [10, 20, 30]:
                    agg = evaluate_from_images(
                        annotations,
                        image_dir,
                        mask_dir,
                        match_radius,
                        tile_metadata,
                        min_area=min_area,
                        max_area=max_area,
                        min_distance=min_distance,
                    )
                    f1, p, r = agg["f1"], agg["precision"], agg["recall"]
                    tp, fp, fn = agg.get("tp", 0), agg.get("fp", 0), agg.get("fn", 0)

                    # Only print interesting results
                    if f1 > 0.05:
                        print(
                            f"{min_distance:>8} {min_area:>8} {max_area:>8} {match_radius:>6} | "
                            f"{p:>5.2f} {r:>5.2f} {f1:>5.2f} | {tp:>4} {fp:>4} {fn:>4}"
                        )

                    if f1 > best_f1:
                        best_f1 = f1
                        best_params = {
                            "min_distance": min_distance,
                            "min_area": min_area,
                            "max_area": max_area,
                            "match_radius": match_radius,
                            "f1": f1,
                            "precision": p,
                            "recall": r,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                        }

    print(f"\n=== Best: F1={best_f1:.3f} ===")
    for k, v in best_params.items():
        print(f"  {k}: {v}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate detections against annotations"
    )
    parser.add_argument(
        "--annotations", type=Path, required=True, help="Path to annotations.json"
    )
    parser.add_argument(
        "--detections",
        type=Path,
        default=Path("artifacts/detections"),
        help="Detection dir",
    )
    parser.add_argument(
        "--tile-metadata",
        type=Path,
        default=Path("artifacts/annotation/tile_metadata.json"),
        help="Tile metadata JSON (for accurate tile bounds)",
    )
    parser.add_argument(
        "--match-radius",
        type=float,
        default=20.0,
        help="Max distance (px) to match detected to annotated centroid",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run parameter sweep (requires --image-dir)",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Image directory (required for --sweep)",
    )
    parser.add_argument(
        "--mask-dir", type=Path, default=Path("artifacts/masks"), help="Mask directory"
    )
    args = parser.parse_args()

    with open(args.annotations) as f:
        annotations = json.load(f)

    tile_metadata = None
    if args.tile_metadata.exists():
        with open(args.tile_metadata) as f:
            tile_metadata = json.load(f)

    if args.sweep:
        if not args.image_dir:
            parser.error("--sweep requires --image-dir")
        mask_dir = args.mask_dir if args.mask_dir.exists() else None
        run_sweep(annotations, args.image_dir.expanduser(), mask_dir, tile_metadata)
        return

    # Standard evaluation against saved detections
    image_ids = sorted(set(t["image_id"] for t in annotations.values()))
    print(
        f"Evaluating {len(image_ids)} annotated images "
        f"(match radius={args.match_radius}px, tile-restricted)"
    )
    print()

    agg = evaluate_from_detections(
        annotations, args.detections, args.match_radius, tile_metadata
    )

    print("\n=== Aggregate ===")
    print(f"  Precision: {agg['precision']:.3f}")
    print(f"  Recall:    {agg['recall']:.3f}")
    print(f"  F1:        {agg['f1']:.3f}")
    print(f"  TP={agg.get('tp', 0)}, FP={agg.get('fp', 0)}, FN={agg.get('fn', 0)}")

    if agg["precision"] < 0.5:
        print("\n  -> Low precision: try increasing min_area or min_distance")
    if agg["recall"] < 0.5:
        print("\n  -> Low recall: try decreasing min_area or min_distance")


if __name__ == "__main__":
    main()
