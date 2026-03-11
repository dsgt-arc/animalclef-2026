#!/usr/bin/env python3
"""Sweep threshold_abs on the original round-00 model against annotated tiles.

Runs prediction on just the 3 annotated images (CPU, no TTA for speed)
at multiple thresholds and reports P/R/F1 for each.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
).expanduser()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/models/round-00/best.pth")
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("artifacts/annotation/annotations-round-01.json"),
    )
    parser.add_argument(
        "--tile-metadata",
        type=Path,
        default=Path("artifacts/annotation/tile_metadata.json"),
    )
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--mask-dir", type=Path, default=Path("artifacts/masks"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--match-radius", type=float, default=20.0)
    args = parser.parse_args()

    from lizard_scales.model import build_model
    from lizard_scales.predict import predict_tiled

    # Load model
    config_path = args.model.parent / "config.json"
    target_width = None
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        encoder_name = config.get("encoder_name", "resnet34")
        target_width = config.get("target_width")
    else:
        encoder_name = "resnet34"

    model = build_model(encoder_name=encoder_name)
    model.load_state_dict(
        torch.load(args.model, map_location=args.device, weights_only=True)
    )
    model = model.to(args.device)
    model.eval()

    # Load annotations + tile metadata
    with open(args.annotations) as f:
        annotations = json.load(f)
    with open(args.tile_metadata) as f:
        tile_meta = json.load(f)

    # Get unique image IDs with GT points
    image_ids = sorted(set(v["image_id"] for v in annotations.values()))

    # Pre-load images and masks
    images = {}
    masks = {}
    for image_id in image_ids:
        img_path = args.image_dir / f"{image_id}.jpg"
        if not img_path.exists():
            continue
        images[image_id] = np.array(Image.open(img_path).convert("RGB"))
        mask_path = args.mask_dir / f"{image_id}.png"
        if mask_path.exists():
            mask = np.array(Image.open(mask_path).convert("L")) > 127
            h, w = images[image_id].shape[:2]
            if mask.shape != (h, w):
                import cv2

                mask = cv2.resize(
                    mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            masks[image_id] = mask

    # Collect GT points per image (restricted to annotated tiles)
    gt_per_image = {}
    annotated_tiles_per_image = {}
    for image_id in image_ids:
        gt_points = []
        atiles = set()
        for tile_name, tile_ann in annotations.items():
            if tile_ann["image_id"] == image_id:
                gt_points.extend(tile_ann["points_image"])
                atiles.add((tile_ann["row"], tile_ann["col"]))
        gt_per_image[image_id] = np.array(gt_points) if gt_points else np.empty((0, 2))
        annotated_tiles_per_image[image_id] = atiles

    # Run predictions at different thresholds (no TTA for speed)
    thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]

    print(
        f"{'thresh':>8} {'P':>8} {'R':>8} {'F1':>8} {'TP':>6} {'FP':>6} {'FN':>6} {'med_det':>8}"
    )
    print("-" * 70)

    for thresh in thresholds:
        total_tp, total_fp, total_fn = 0, 0, 0
        total_dets = []

        for image_id in image_ids:
            if image_id not in images:
                continue

            raw_dets = predict_tiled(
                model,
                images[image_id],
                mask=masks.get(image_id),
                threshold_abs=thresh,
                device=args.device,
                use_tta=False,
                target_width=target_width,
            )

            # Filter to annotated tile regions
            det_points = (
                np.array([[d.cx, d.cy] for d in raw_dets])
                if raw_dets
                else np.empty((0, 2))
            )
            total_dets.append(len(det_points))

            if len(det_points) > 0:
                keep = []
                for i, (x, y) in enumerate(det_points):
                    for t in tile_meta["tiles"]:
                        if (
                            t["image_id"] == image_id
                            and (t["row"], t["col"])
                            in annotated_tiles_per_image[image_id]
                            and t["x0"] <= x <= t["x1"]
                            and t["y0"] <= y <= t["y1"]
                        ):
                            keep.append(i)
                            break
                det_filtered = det_points[keep] if keep else np.empty((0, 2))
            else:
                det_filtered = det_points

            gt = gt_per_image[image_id]

            # Match
            if len(gt) == 0 and len(det_filtered) == 0:
                continue
            elif len(gt) == 0:
                total_fp += len(det_filtered)
            elif len(det_filtered) == 0:
                total_fn += len(gt)
            else:
                gt_tree = cKDTree(gt)
                dists, indices = gt_tree.query(det_filtered)
                order = np.argsort(dists)
                matched_gt = set()
                tp = 0
                for det_idx in order:
                    gt_idx = indices[det_idx]
                    if dists[det_idx] <= args.match_radius and gt_idx not in matched_gt:
                        matched_gt.add(gt_idx)
                        tp += 1
                total_tp += tp
                total_fp += len(det_filtered) - tp
                total_fn += len(gt) - tp

        p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        med = int(np.median(total_dets)) if total_dets else 0

        print(
            f"{thresh:>8.2f} {p:>8.3f} {r:>8.3f} {f1:>8.3f} {total_tp:>6} {total_fp:>6} {total_fn:>6} {med:>8}"
        )


if __name__ == "__main__":
    main()
