"""CLI for DINOv3 scale detector: dinov3-scales."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
from PIL import Image
from tqdm import tqdm

app = typer.Typer(help="DINOv3 + OT loss scale detector for AnimalCLEF 2026")

DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
)


@app.command("train")
def train(
    annotations: Path = typer.Option(
        Path("artifacts/annotation/annotations-clean.json"),
        help="Path to annotations JSON",
    ),
    tile_metadata: Path = typer.Option(
        Path("artifacts/annotation/tile_metadata.json"),
        help="Path to tile metadata JSON",
    ),
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    output_dir: Path = typer.Option(
        Path("artifacts/models/round-00"), help="Output directory for checkpoints"
    ),
    model_type: str = typer.Option(
        "dinov3", help="Model type: 'dinov3' (frozen ViT) or 'unet' (ResNet34 UNet)"
    ),
    pretrained: str = typer.Option(
        "facebook/dinov3-vitb16-pretrain-lvd1689m", help="HuggingFace model ID (dinov3)"
    ),
    loss_type: str = typer.Option(
        "ot",
        help="Loss type: 'ot' (optimal transport), 'focal' (Gaussian focal), "
        "'focal-count' (focal + count reg), 'focal-count-auto' (uncertainty-weighted)",
    ),
    epochs: int = typer.Option(300, help="Number of training epochs"),
    batch_size: int = typer.Option(16, help="Batch size"),
    lr: float = typer.Option(1e-4, help="Learning rate"),
    sigma: float = typer.Option(5.0, help="Gaussian sigma for heatmap"),
    target_size: int = typer.Option(256, help="Pad/crop tiles to this size"),
    target_width: int | None = typer.Option(
        None, help="Normalize images to this width (resolution normalization)"
    ),
    lambda_ot: float = typer.Option(0.1, help="Weight for OT loss"),
    lambda_tv: float = typer.Option(0.01, help="Weight for TV regularization"),
    ot_blur: float = typer.Option(5.0, help="Sinkhorn blur parameter"),
    device: str = typer.Option("auto", help="Device: auto, cuda, or cpu"),
):
    """Train the DINOv3 scale detector."""
    from .train import train_model

    image_dir = image_dir.expanduser()

    typer.echo(f"Training {model_type} detector: loss={loss_type}, epochs={epochs}")
    best = train_model(
        annotations_path=annotations,
        tile_metadata_path=tile_metadata,
        image_dir=image_dir,
        output_dir=output_dir,
        model_type=model_type,
        pretrained=pretrained,
        loss_type=loss_type,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        sigma=sigma,
        target_size=target_size,
        target_width=target_width,
        lambda_ot=lambda_ot,
        lambda_tv=lambda_tv,
        ot_blur=ot_blur,
        device=device,
    )
    typer.echo(f"Best checkpoint saved to {best}")


def _load_model(
    model_path: Path,
    config_path: Path | None,
    target_width: int | None,
    device: str,
):
    """Load model from checkpoint, returning (model, model_type, target_width)."""
    import json as json_mod

    import torch

    from .model import build_model

    if config_path is None:
        config_path = model_path.parent / "config.json"
    pretrained = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    model_type = "dinov3"
    if config_path.exists():
        with open(config_path) as f:
            config = json_mod.load(f)
        pretrained = config.get("pretrained", pretrained)
        model_type = config.get("model_type", "dinov3")
        if target_width is None:
            target_width = config.get("target_width")

    if model_type == "unet":
        from lizard_scales.model import build_model as build_unet

        model = build_unet()
        state = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    else:
        model = build_model(pretrained=pretrained)
        decoder_state = torch.load(model_path, map_location=device, weights_only=True)
        full_state = model.state_dict()
        full_state.update(decoder_state)
        model.load_state_dict(full_state)
    model = model.to(device)
    model.eval()
    return model, model_type, target_width


@app.command("predict")
def predict(
    model_path: Path = typer.Option(
        ..., "--model", help="Path to trained model checkpoint (.pth)"
    ),
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    mask_dir: Path | None = typer.Option(None, help="Directory containing mask PNGs"),
    output_dir: Path = typer.Option(
        Path("artifacts/detections-learned"),
        help="Output directory for detection JSONs",
    ),
    tile_size: int = typer.Option(512, help="Tile size for inference"),
    tile_overlap: int = typer.Option(64, help="Overlap between tiles"),
    edge_margin: int = typer.Option(32, help="Discard peaks near tile edges"),
    min_distance: int = typer.Option(5, help="Min distance between peaks"),
    threshold: float = typer.Option(0.1, help="Confidence threshold"),
    area_ratio_max: float = typer.Option(2.0, help="Max area ratio for lattice edges"),
    no_tta: bool = typer.Option(False, help="Disable test-time augmentation"),
    target_width: int | None = typer.Option(
        None, help="Normalize images to this width (auto-loaded from config if not set)"
    ),
    device: str = typer.Option("auto", help="Device: auto, cuda, or cpu"),
    max_images: int | None = typer.Option(None, help="Limit images for smoke test"),
    config_path: Path | None = typer.Option(
        None, "--config", help="Model config JSON (auto-detected)"
    ),
):
    """Run DINOv3 scale detector on images, with lattice post-processing."""
    import torch

    from lizard_scales.cli import _load_mask
    from lizard_scales.lattice import (
        build_lattice,
        classify_dark_light,
        extract_largest_component,
        lattice_to_json,
        median_filter_detections,
        save_lattice,
    )

    from .predict import predict_tiled

    image_dir = image_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, model_type, target_width = _load_model(
        model_path, config_path, target_width, device
    )

    image_paths = sorted(image_dir.glob("*.jpg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]

    width_msg = f", target_width={target_width}" if target_width else ""
    typer.echo(
        f"Predicting on {len(image_paths)} images "
        f"(device={device}, TTA={'off' if no_tta else 'on'}{width_msg})"
    )

    for img_path in tqdm(image_paths, desc="Predicting"):
        image_id = img_path.stem
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = _load_mask(mask_dir, image_id, image.shape[:2])

        raw_dets = predict_tiled(
            model,
            image,
            mask=mask,
            tile_size=tile_size,
            overlap=tile_overlap,
            edge_margin=edge_margin,
            min_distance=min_distance,
            threshold_abs=threshold,
            device=device,
            use_tta=not no_tta,
            target_width=target_width,
        )

        # Post-process through lattice pipeline
        filtered = median_filter_detections(raw_dets)
        edges = build_lattice(filtered, area_ratio_max=area_ratio_max)
        lattice_dets, lattice_edges = extract_largest_component(filtered, edges)
        classify_dark_light(image, lattice_dets)

        data = lattice_to_json(image_id, lattice_dets, lattice_edges, image.shape[:2])
        save_lattice(output_dir / f"{image_id}.json", data)

    typer.echo(f"Saved {len(image_paths)} detection files to {output_dir}")

    # Auto-run diagnostics
    from lizard_scales.diagnostics import format_summary, summarize_detections

    summary = summarize_detections(output_dir)
    typer.echo(format_summary(summary))


@app.command("eval-sweep")
def eval_sweep(
    model_path: Path = typer.Option(
        ..., "--model", help="Path to trained model checkpoint (.pth)"
    ),
    annotations: Path = typer.Option(..., help="Path to annotations JSON"),
    tile_metadata: Path = typer.Option(..., help="Path to tile metadata JSON"),
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    mask_dir: Path | None = typer.Option(None, help="Directory containing mask PNGs"),
    thresholds: str = typer.Option(
        "0.01,0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5",
        help="Comma-separated detection thresholds to sweep",
    ),
    tile_size: int = typer.Option(512, help="Tile size for inference"),
    tile_overlap: int = typer.Option(64, help="Overlap between tiles"),
    edge_margin: int = typer.Option(32, help="Discard peaks near tile edges"),
    min_distance: int = typer.Option(5, help="Min distance between peaks"),
    match_radius: float = typer.Option(20.0, help="Match radius in pixels"),
    no_tta: bool = typer.Option(False, help="Disable test-time augmentation"),
    target_width: int | None = typer.Option(
        None, help="Normalize images to this width"
    ),
    device: str = typer.Option("auto", help="Device: auto, cuda, or cpu"),
    config_path: Path | None = typer.Option(
        None, "--config", help="Model config JSON (auto-detected)"
    ),
):
    """Sweep detection thresholds and report P/R/F1 for each."""
    import json as json_mod

    import torch
    from scipy.spatial import cKDTree

    from lizard_scales.cli import _load_mask

    from .predict import predict_tiled

    image_dir = image_dir.expanduser()

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, model_type, target_width = _load_model(
        model_path, config_path, target_width, device
    )

    # Parse thresholds
    threshold_list = [float(t.strip()) for t in thresholds.split(",")]

    # Load annotations
    with open(annotations) as f:
        ann = json_mod.load(f)
    with open(tile_metadata) as f:
        tile_meta = json_mod.load(f)

    # Collect GT points per image and annotated tile regions
    image_ids = sorted(set(t["image_id"] for t in ann.values()))
    gt_per_image: dict[str, np.ndarray] = {}
    tile_regions_per_image: dict[str, list[dict]] = {}

    for image_id in image_ids:
        gt_points = []
        annotated_tiles = set()
        for tile_data in ann.values():
            if tile_data["image_id"] == image_id:
                gt_points.extend(tile_data["points_image"])
                annotated_tiles.add((tile_data["row"], tile_data["col"]))
        gt_per_image[image_id] = np.array(gt_points) if gt_points else np.empty((0, 2))

        # Collect tile bounds for filtering detections to annotated regions
        regions = []
        for t in tile_meta["tiles"]:
            if t["image_id"] == image_id and (t["row"], t["col"]) in annotated_tiles:
                regions.append(t)
        tile_regions_per_image[image_id] = regions

    typer.echo(
        f"Sweeping {len(threshold_list)} thresholds on {len(image_ids)} images "
        f"(match_radius={match_radius}px)"
    )

    # Per-threshold accumulators
    thresh_counts = {t: [0, 0, 0] for t in threshold_list}  # tp, fp, fn

    # Outer loop: images (load once), inner loop: thresholds
    for image_id in tqdm(image_ids, desc="Images"):
        img_path = image_dir / f"{image_id}.jpg"
        if not img_path.exists():
            continue

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = _load_mask(mask_dir, image_id, image.shape[:2])
        gt_points = gt_per_image[image_id]
        regions = tile_regions_per_image[image_id]

        for thresh in threshold_list:
            raw_dets = predict_tiled(
                model,
                image,
                mask=mask,
                tile_size=tile_size,
                overlap=tile_overlap,
                edge_margin=edge_margin,
                min_distance=min_distance,
                threshold_abs=thresh,
                device=device,
                use_tta=not no_tta,
                target_width=target_width,
            )

            # Extract detection coordinates
            det_points = (
                np.array([[d.cx, d.cy] for d in raw_dets])
                if raw_dets
                else np.empty((0, 2))
            )

            # Filter detections to annotated tile regions
            if regions and len(det_points) > 0:
                keep = []
                for i, (x, y) in enumerate(det_points):
                    for t in regions:
                        if t["x0"] <= x <= t["x1"] and t["y0"] <= y <= t["y1"]:
                            keep.append(i)
                            break
                det_points = det_points[keep] if keep else np.empty((0, 2))

            # Match detections to GT using cKDTree
            if len(gt_points) == 0 and len(det_points) == 0:
                tp, fp, fn = 0, 0, 0
            elif len(gt_points) == 0:
                tp, fp, fn = 0, len(det_points), 0
            elif len(det_points) == 0:
                tp, fp, fn = 0, 0, len(gt_points)
            else:
                gt_tree = cKDTree(gt_points)
                dists, indices = gt_tree.query(det_points)
                order = np.argsort(dists)
                matched_gt = set()
                tp = 0
                for det_idx in order:
                    gt_idx = indices[det_idx]
                    if dists[det_idx] <= match_radius and gt_idx not in matched_gt:
                        matched_gt.add(gt_idx)
                        tp += 1
                fp = len(det_points) - tp
                fn = len(gt_points) - tp

            thresh_counts[thresh][0] += tp
            thresh_counts[thresh][1] += fp
            thresh_counts[thresh][2] += fn

    results = []
    for thresh in threshold_list:
        total_tp, total_fp, total_fn = thresh_counts[thresh]
        p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        results.append((thresh, p, r, f1, total_tp, total_fp, total_fn))

    # Print results table
    typer.echo("\n  Thresh   P       R       F1      TP    FP    FN")
    typer.echo("  " + "-" * 54)
    best_f1_idx = max(range(len(results)), key=lambda i: results[i][3])
    for i, (thresh, p, r, f1, tp, fp, fn) in enumerate(results):
        marker = " *" if i == best_f1_idx else ""
        typer.echo(
            f"  {thresh:<8.3f} {p:.3f}   {r:.3f}   {f1:.3f}   {tp:<5d} {fp:<5d} {fn:<5d}{marker}"
        )

    best = results[best_f1_idx]
    typer.echo(
        f"\nBest: threshold={best[0]}, F1={best[3]:.3f} (P={best[1]:.3f} R={best[2]:.3f})"
    )


def main():
    app()
