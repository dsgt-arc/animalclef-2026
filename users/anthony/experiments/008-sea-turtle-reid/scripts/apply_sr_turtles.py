"""Super-resolve small SeaTurtleID2022 images to 256px+ minimum.

Processes turtle images where shorter side < 256px using DRCT-L x4.
Designed for SLURM array jobs: pass --chunk and --num-chunks to partition.

Output structure:
  {output_dir}/
    {split}/{identity}/{filename}.png   (preserves original tree structure)
    manifest.csv                        (tracks all processed images)

Usage:
    # Single GPU (all images):
    python scripts/apply_sr_turtles.py

    # Array job (chunk 3 of 16):
    python scripts/apply_sr_turtles.py --chunk 3 --num-chunks 16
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

MAX_INPUT_DIM = 1024


def download_weights(weights_dir: Path) -> Path:
    """Download DRCT-L x4 weights from HuggingFace if not cached."""
    weights_dir.mkdir(parents=True, exist_ok=True)

    for cached in weights_dir.glob("*.pth"):
        print(f"Using cached weights: {cached}")
        return cached

    print("Downloading DRCT-L x4 weights from HuggingFace...")
    downloaded = hf_hub_download(
        repo_id="ndkhanh95/DRCT",
        filename="DRCT-L_X4.pth",
        local_dir=str(weights_dir),
    )
    return Path(downloaded)


def load_model(weights_path: Path, device: str = "cuda") -> ImageModelDescriptor:
    model = ModelLoader().load_from_file(str(weights_path))
    assert isinstance(model, ImageModelDescriptor)
    model = model.to(torch.device(device)).eval()
    print(f"Model loaded: scale={model.scale}x")
    return model


MAX_SR_PASSES = 3


def sr_image_once(
    model: ImageModelDescriptor, img: Image.Image, device: str = "cuda"
) -> Image.Image:
    """Apply one pass of SR. Downscale large inputs first to keep VRAM reasonable."""
    w, h = img.size
    if max(h, w) > MAX_INPUT_DIM:
        ratio = MAX_INPUT_DIM / max(h, w)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

    tensor = TF.to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
    output = output.squeeze(0).clamp(0, 1).cpu()
    return TF.to_pil_image(output)


def sr_image(
    model: ImageModelDescriptor, img: Image.Image, min_size: int = 256, device: str = "cuda"
) -> tuple[Image.Image, int]:
    """Apply SR repeatedly until shorter side >= min_size (up to MAX_SR_PASSES).

    Returns (sr_image, num_passes).
    """
    passes = 0
    while min(img.size) < min_size and passes < MAX_SR_PASSES:
        img = sr_image_once(model, img, device=device)
        passes += 1
    return img, passes


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser(),
        help="Path to animal-clef-2026 data root",
    ),
    output_dir: Path = typer.Option(
        Path("~/scratch/animalclef-2026/artifacts/sr-turtles").expanduser(),
        help="Output directory for SR images",
    ),
    weights_dir: Path = typer.Option(
        Path("~/scratch/animalclef-2026/artifacts/sr-weights").expanduser(),
        help="Directory for model weights",
    ),
    min_size: int = typer.Option(256, help="Minimum shorter-side threshold"),
    chunk: int = typer.Option(0, help="Array task index (0-based)"),
    num_chunks: int = typer.Option(1, help="Total number of array tasks"),
    device: str = typer.Option("cuda", help="Device for inference"),
):
    """Super-resolve SeaTurtleID2022 images below min_size threshold."""
    meta = pd.read_csv(data_root / "metadata.csv")
    turtles = meta[meta["dataset"] == "SeaTurtleID2022"].copy()

    print(f"Total turtle images: {len(turtles)}")

    # Find images below threshold
    sizes = []
    for _, row in tqdm(turtles.iterrows(), total=len(turtles), desc="Checking sizes"):
        img_path = data_root / row["path"]
        if img_path.exists():
            img = Image.open(img_path)
            w, h = img.size
            sizes.append(min(w, h))
        else:
            sizes.append(9999)  # skip missing

    turtles["shorter_side"] = sizes
    need_sr = turtles[turtles["shorter_side"] < min_size].copy()
    need_sr = need_sr.sort_values("image_id").reset_index(drop=True)

    print(f"Images below {min_size}px: {len(need_sr)} / {len(turtles)}")

    # Partition for array jobs
    chunk_size = (len(need_sr) + num_chunks - 1) // num_chunks
    start = chunk * chunk_size
    end = min(start + chunk_size, len(need_sr))
    chunk_df = need_sr.iloc[start:end]

    print(f"Chunk {chunk}/{num_chunks}: images {start}-{end} ({len(chunk_df)} images)")

    if len(chunk_df) == 0:
        print("Nothing to process in this chunk.")
        return

    # Load model
    weights_path = download_weights(weights_dir)
    model = load_model(weights_path, device=device)

    # Process images
    output_dir = Path(output_dir)
    records = []

    for _, row in tqdm(chunk_df.iterrows(), total=len(chunk_df), desc=f"SR chunk {chunk}"):
        img_path = data_root / row["path"]
        try:
            img = Image.open(img_path).convert("RGB")
            orig_w, orig_h = img.size

            sr_img, n_passes = sr_image(model, img, min_size=min_size, device=device)
            sr_w, sr_h = sr_img.size

            # Preserve directory structure: split/identity/filename.png
            rel = Path(row["path"])
            # e.g. images/SeaTurtleID2022/train/t001/foo.JPG -> train/t001/foo.png
            parts = rel.parts
            # Find the split part (train/test) and keep everything after SeaTurtleID2022/
            sea_idx = next(i for i, p in enumerate(parts) if p == "SeaTurtleID2022")
            out_rel = Path(*parts[sea_idx + 1 :]).with_suffix(".png")
            save_path = output_dir / out_rel
            save_path.parent.mkdir(parents=True, exist_ok=True)
            sr_img.save(save_path)

            records.append(
                {
                    "image_id": row["image_id"],
                    "split": row["split"],
                    "identity": row.get("identity", ""),
                    "original_path": str(img_path),
                    "sr_path": str(save_path),
                    "original_w": orig_w,
                    "original_h": orig_h,
                    "sr_w": sr_w,
                    "sr_h": sr_h,
                    "original_shorter": min(orig_w, orig_h),
                    "sr_shorter": min(sr_w, sr_h),
                    "sr_passes": n_passes,
                }
            )
        except Exception as e:
            print(f"  Error: {img_path}: {e}")

    # Save chunk manifest
    if records:
        manifest = pd.DataFrame(records)
        manifest_path = output_dir / f"manifest_chunk{chunk:02d}.csv"
        manifest.to_csv(manifest_path, index=False)
        print(f"\nSaved manifest: {manifest_path} ({len(manifest)} images)")
        print(
            f"  SR shorter-side range: {manifest['sr_shorter'].min()}-{manifest['sr_shorter'].max()}"
        )
        for p in sorted(manifest["sr_passes"].unique()):
            count = (manifest["sr_passes"] == p).sum()
            print(f"  {count} images needed {p} SR pass(es)")
        below = (manifest["sr_shorter"] < min_size).sum()
        if below > 0:
            print(
                f"  WARNING: {below} images still below {min_size}px after {MAX_SR_PASSES} passes"
            )


if __name__ == "__main__":
    app()
