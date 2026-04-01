"""Apply super-resolution to wildlife images using DRCT via spandrel.

Two modes of operation:
  - Track A (turtle): upscale sub-threshold images to recover resolution
  - Track B (lynx): enhance all images to sharpen texture/denoise IR grain
"""

from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms.functional as TF
import typer
from huggingface_hub import hf_hub_download
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader
from tqdm import tqdm

app = typer.Typer()

# Max input dimension before we tile (to avoid OOM on RTX 6000 with ~24GB)
MAX_INPUT_DIM = 1024


def download_weights(weights_dir: Path, scale: int = 4) -> Path:
    """Download SR weights from HuggingFace if not cached.

    Available weights (all x4 only — no x2 checkpoints exist on HF):
      - DRCT-L x4: ndkhanh95/DRCT / DRCT-L_X4.pth
      - HAT x4: Acly/hat / HAT_SRx4_ImageNet-pretrain.pth (fallback)
    """
    weights_dir.mkdir(parents=True, exist_ok=True)

    if scale != 4:
        print(
            f"Warning: only x4 weights available on HuggingFace, using x4 instead of x{scale}"
        )

    # Check for any cached weights first
    for cached in weights_dir.glob("*.pth"):
        print(f"Using cached weights: {cached}")
        return cached

    # Primary: DRCT-L x4
    print("Downloading DRCT-L x4 weights from HuggingFace...")
    try:
        downloaded = hf_hub_download(
            repo_id="ndkhanh95/DRCT",
            filename="DRCT-L_X4.pth",
            local_dir=str(weights_dir),
        )
        print(f"Downloaded to: {downloaded}")
        return Path(downloaded)
    except Exception as e:
        # Fallback: HAT x4
        print(f"DRCT download failed ({e}), trying HAT x4...")
        downloaded = hf_hub_download(
            repo_id="Acly/hat",
            filename="HAT_SRx4_ImageNet-pretrain.pth",
            local_dir=str(weights_dir),
        )
        return Path(downloaded)


def load_model(weights_path: Path, device: str = "cuda") -> ImageModelDescriptor:
    """Load SR model via spandrel."""
    print(f"Loading model from {weights_path}...")
    model = ModelLoader().load_from_file(str(weights_path))
    assert isinstance(model, ImageModelDescriptor)
    model = model.to(torch.device(device)).eval()
    print(f"Model loaded: scale={model.scale}x, input_channels={model.input_channels}")
    return model


def sr_image(
    model: ImageModelDescriptor, img: Image.Image, device: str = "cuda"
) -> Image.Image:
    """Apply super-resolution to a single PIL image.

    For images larger than MAX_INPUT_DIM, downscale first so the SR model
    acts as a quality enhancer rather than a pure upscaler. This keeps VRAM
    and runtime practical for large camera trap images.
    """
    w, h = img.size

    # Downscale large images to fit within MAX_INPUT_DIM before SR
    if max(h, w) > MAX_INPUT_DIM:
        ratio = MAX_INPUT_DIM / max(h, w)
        new_w, new_h = int(w * ratio), int(h * ratio)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    tensor = TF.to_tensor(img).unsqueeze(0).to(device)  # (1, C, H, W)

    with torch.no_grad():
        output = model(tensor)

    output = output.squeeze(0).clamp(0, 1).cpu()
    return TF.to_pil_image(output)


def _tiled_sr(
    model: ImageModelDescriptor,
    tensor: torch.Tensor,
    tile_size: int = 512,
    overlap: int = 32,
) -> torch.Tensor:
    """Tiled SR inference for large images."""
    _, c, h, w = tensor.shape
    scale = model.scale
    out_h, out_w = h * scale, w * scale
    output = torch.zeros(1, c, out_h, out_w, device=tensor.device)
    weight = torch.zeros(1, 1, out_h, out_w, device=tensor.device)

    step = tile_size - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            # Clamp tile boundaries
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(0, y_end - tile_size)
            x_start = max(0, x_end - tile_size)

            tile = tensor[:, :, y_start:y_end, x_start:x_end]
            sr_tile = model(tile)

            # Output coordinates
            oy_start, ox_start = y_start * scale, x_start * scale
            oy_end, ox_end = y_end * scale, x_end * scale

            output[:, :, oy_start:oy_end, ox_start:ox_end] += sr_tile
            weight[:, :, oy_start:oy_end, ox_start:ox_end] += 1

    return output / weight.clamp(min=1)


def process_images(
    model: ImageModelDescriptor,
    image_paths: list[Path],
    image_ids: list,
    output_dir: Path,
    dataset: str,
    device: str = "cuda",
) -> pd.DataFrame:
    """Process a batch of images through SR and save results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for img_path, img_id in tqdm(
        zip(image_paths, image_ids),
        total=len(image_paths),
        desc=f"SR {dataset}",
    ):
        try:
            img = Image.open(img_path).convert("RGB")
            original_size = img.size  # (w, h)
            sr_img = sr_image(model, img, device=device)

            # Save as PNG (lossless) to avoid JPEG recompression artifacts
            rel_path = f"{dataset}/{img_path.stem}.png"
            save_path = output_dir / rel_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            sr_img.save(save_path)

            records.append(
                {
                    "image_id": img_id,
                    "dataset": dataset,
                    "original_path": str(img_path),
                    "sr_path": str(save_path),
                    "original_w": original_size[0],
                    "original_h": original_size[1],
                    "sr_w": sr_img.size[0],
                    "sr_h": sr_img.size[1],
                }
            )
        except Exception as e:
            print(f"  Error processing {img_path}: {e}")

    return pd.DataFrame(records)


@app.command()
def main(
    data_root: Path = typer.Argument(..., help="Path to animal-clef-2026 data root"),
    resolution_stats: Path = typer.Option(
        "artifacts/resolution-profile/resolution_stats.csv",
        help="Resolution stats CSV from Phase 1",
    ),
    output_dir: Path = typer.Option(
        "artifacts/sr-images", help="Output directory for SR images"
    ),
    weights_dir: Path = typer.Option(
        "artifacts/weights", help="Directory for model weights"
    ),
    scale: int = typer.Option(4, help="SR scale factor (only x4 weights available)"),
    threshold: int = typer.Option(128, help="Track A: shorter-side threshold in px"),
    track: str = typer.Option(
        "both", help="Which track to run: 'turtle', 'lynx', or 'both'"
    ),
    max_images: int = typer.Option(0, help="Max images per track (0 = all)"),
    device: str = typer.Option("cuda", help="Device for inference"),
):
    """Apply DRCT super-resolution for wildlife re-ID preprocessing."""
    # Load resolution stats
    stats = pd.read_csv(resolution_stats)
    meta = pd.read_csv(data_root / "metadata.csv")

    # Download and load model
    weights_path = download_weights(weights_dir, scale=scale)
    model = load_model(weights_path, device=device)

    all_manifests = []

    # Track A: SeaTurtleID2022 — resolution recovery (sub-threshold only)
    if track in ("turtle", "both"):
        turtle_stats = stats[stats["dataset"] == "SeaTurtleID2022"]
        turtle_low = turtle_stats[turtle_stats["shorter_side"] < threshold]
        turtle_ids = set(turtle_low["image_id"])

        turtle_meta = meta[
            (meta["dataset"] == "SeaTurtleID2022") & (meta["image_id"].isin(turtle_ids))
        ]

        print("\n=== Track A: SeaTurtleID2022 ===")
        print(f"  Images below {threshold}px: {len(turtle_meta)}")

        if len(turtle_meta) > 0:
            if max_images > 0:
                turtle_meta = turtle_meta.sample(
                    n=min(max_images, len(turtle_meta)), random_state=42
                )
                print(
                    f"  Sampled {len(turtle_meta)} images (--max-images {max_images})"
                )
            paths = [data_root / p for p in turtle_meta["path"]]
            ids = turtle_meta["image_id"].tolist()
            manifest = process_images(
                model, paths, ids, output_dir, "SeaTurtleID2022", device
            )
            all_manifests.append(manifest)
        else:
            print("  No images to process for Track A.")

    # Track B: LynxID2025 — quality enhancement (all images)
    if track in ("lynx", "both"):
        lynx_meta = meta[meta["dataset"] == "LynxID2025"]

        print("\n=== Track B: LynxID2025 ===")
        print(f"  Total images: {len(lynx_meta)}")

        if max_images > 0:
            lynx_meta = lynx_meta.sample(
                n=min(max_images, len(lynx_meta)), random_state=42
            )
            print(f"  Sampled {len(lynx_meta)} images (--max-images {max_images})")

        paths = [data_root / p for p in lynx_meta["path"]]
        ids = lynx_meta["image_id"].tolist()
        manifest = process_images(model, paths, ids, output_dir, "LynxID2025", device)
        all_manifests.append(manifest)

    # Save combined manifest
    if all_manifests:
        combined = pd.concat(all_manifests, ignore_index=True)
        manifest_path = output_dir / "manifest.csv"
        combined.to_csv(manifest_path, index=False)
        print(f"\nManifest saved: {manifest_path} ({len(combined)} images)")
    else:
        print("\nNo images processed.")


if __name__ == "__main__":
    app()
