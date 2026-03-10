#!/usr/bin/env python3
"""Visualize model heatmap outputs overlaid on images.

Generates per-image heatmap overlays for the annotated images,
plus tile-level crops showing heatmap vs ground truth annotations.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
).expanduser()


def predict_full_heatmap(
    model: torch.nn.Module,
    image: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Predict stitched heatmap and radius map for full image (no TTA, for speed)."""
    h, w = image.shape[:2]
    stride = tile_size - overlap
    heatmap = np.zeros((h, w), dtype=np.float32)
    radius_map = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    model.eval()
    for y0 in range(0, h, stride):
        for x0 in range(0, w, stride):
            y1 = min(y0 + tile_size, h)
            x1 = min(x0 + tile_size, w)
            tile = image[y0:y1, x0:x1]
            th, tw = tile.shape[:2]

            pad_h = max(0, tile_size - th)
            pad_w = max(0, tile_size - tw)
            if pad_h > 0 or pad_w > 0:
                tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

            t = torch.from_numpy(tile.transpose(2, 0, 1).astype(np.float32) / 255.0)
            t = t.unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(t)

            hm = torch.sigmoid(pred[0, 0]).cpu().numpy()[:th, :tw]
            rm = pred[0, 1].cpu().numpy()[:th, :tw]

            heatmap[y0:y1, x0:x1] += hm
            radius_map[y0:y1, x0:x1] += rm
            counts[y0:y1, x0:x1] += 1.0

    counts = np.maximum(counts, 1.0)
    return heatmap / counts, radius_map / counts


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
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/visualizations-heatmaps")
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from lizard_scales.model import build_model

    # Load config
    config_path = args.model.parent / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        encoder_name = config.get("encoder_name", "resnet34")
    else:
        encoder_name = "resnet34"

    model = build_model(encoder_name=encoder_name)
    model.load_state_dict(
        torch.load(args.model, map_location=args.device, weights_only=True)
    )
    model = model.to(args.device)
    model.eval()

    # Load annotations
    with open(args.annotations) as f:
        annotations = json.load(f)
    with open(args.tile_metadata) as f:
        tile_meta = json.load(f)

    tile_bounds = {t["tile_name"]: t for t in tile_meta["tiles"]}

    # Get unique image IDs
    image_ids = sorted(set(v["image_id"] for v in annotations.values()))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for image_id in image_ids:
        img_path = args.image_dir / f"{image_id}.jpg"
        if not img_path.exists():
            print(f"  Skipping {image_id}: image not found")
            continue

        print(f"Processing {image_id}...")
        image = np.array(Image.open(img_path).convert("RGB"))
        h, w = image.shape[:2]

        # Load mask
        mask_path = args.mask_dir / f"{image_id}.png"
        mask = None
        if mask_path.exists():
            mask = np.array(Image.open(mask_path).convert("L")) > 127

        # Predict full heatmap
        heatmap, radius_map = predict_full_heatmap(model, image, device=args.device)

        # Apply mask to heatmap for visualization
        if mask is not None:
            if mask.shape != (h, w):
                import cv2

                mask = cv2.resize(
                    mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            heatmap_masked = heatmap * mask
        else:
            heatmap_masked = heatmap

        # --- Full image heatmap overlay ---
        fig, axes = plt.subplots(1, 3, figsize=(24, 8))

        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(image)
        im = axes[1].imshow(
            heatmap_masked,
            cmap="hot",
            alpha=0.6,
            vmin=0,
            vmax=max(0.5, heatmap_masked.max()),
        )
        axes[1].set_title(f"Heatmap overlay (max={heatmap_masked.max():.3f})")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046)

        axes[2].imshow(
            heatmap_masked, cmap="hot", vmin=0, vmax=max(0.5, heatmap_masked.max())
        )
        axes[2].set_title("Heatmap only")
        axes[2].axis("off")

        fig.suptitle(f"{image_id}", fontsize=14)
        fig.tight_layout()
        fig.savefig(
            args.output_dir / f"{image_id}_full.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

        # --- Per-tile crops with annotations ---
        tiles_for_image = {
            k: v
            for k, v in annotations.items()
            if v["image_id"] == image_id and v["n_points"] > 0
        }

        if not tiles_for_image:
            continue

        n_tiles = len(tiles_for_image)
        fig, axes = plt.subplots(n_tiles, 3, figsize=(18, 6 * n_tiles))
        if n_tiles == 1:
            axes = axes[np.newaxis, :]

        for i, (tile_name, tile_ann) in enumerate(sorted(tiles_for_image.items())):
            bounds = tile_bounds[tile_name]
            x0, y0, x1, y1 = bounds["x0"], bounds["y0"], bounds["x1"], bounds["y1"]

            tile_img = image[y0:y1, x0:x1]
            tile_hm = heatmap[y0:y1, x0:x1]

            gt_points = np.array(tile_ann["points_tile"])

            # Image + GT points
            axes[i, 0].imshow(tile_img)
            if len(gt_points) > 0:
                axes[i, 0].scatter(
                    gt_points[:, 0],
                    gt_points[:, 1],
                    c="lime",
                    s=8,
                    marker="+",
                    linewidths=0.5,
                )
            axes[i, 0].set_title(f"{tile_name}\n{len(gt_points)} GT points")
            axes[i, 0].axis("off")

            # Heatmap overlay + GT points
            axes[i, 1].imshow(tile_img)
            im = axes[i, 1].imshow(
                tile_hm, cmap="hot", alpha=0.6, vmin=0, vmax=max(0.3, tile_hm.max())
            )
            if len(gt_points) > 0:
                axes[i, 1].scatter(
                    gt_points[:, 0],
                    gt_points[:, 1],
                    c="lime",
                    s=8,
                    marker="+",
                    linewidths=0.5,
                )
            axes[i, 1].set_title(f"Heatmap + GT (max={tile_hm.max():.3f})")
            axes[i, 1].axis("off")

            # Heatmap only
            axes[i, 2].imshow(tile_hm, cmap="hot", vmin=0, vmax=max(0.3, tile_hm.max()))
            axes[i, 2].set_title("Heatmap only")
            axes[i, 2].axis("off")

        fig.suptitle(f"{image_id} — annotated tiles", fontsize=14)
        fig.tight_layout()
        fig.savefig(
            args.output_dir / f"{image_id}_tiles.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
