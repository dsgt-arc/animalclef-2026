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
        "ot", help="Loss type: 'ot' (optimal transport) or 'focal' (Gaussian focal)"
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
    import json as json_mod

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

    from .model import build_model
    from .predict import predict_tiled

    image_dir = image_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model config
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

    # Build and load model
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


def main():
    app()
