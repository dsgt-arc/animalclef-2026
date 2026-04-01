"""Generate enhanced turtle dataset v2: FBCNN dejpeg → DRCT SR → grayscale enhance → mask.

Full pipeline in one pass (GPU required):
1. FBCNN: remove JPEG block artifacts
2. DRCT x4: multi-pass SR until shorter side >= 256px (skip if already large enough)
3. Resize to target size (512x512)
4. Grayscale + histogram stretch + unsharp masking
5. Local variance + convex hull mask

Output structure:
  {output_dir}/{split}/{identity}/{stem}/
    rgb.png     # enhanced grayscale, 512x512 (3-channel for compatibility)
    mask.png    # binary variance+convex hull mask, 512x512

Usage:
    sbatch jobs/run-prepare-enhanced-v2.sbatch
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
import typer
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader
from tqdm import tqdm

app = typer.Typer()

TARGET_SIZE = 512
MIN_SR_SIZE = 256
MAX_SR_PASSES = 3
MAX_INPUT_DIM = 1024


# --- Model loading ---


def download_drct(weights_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    for cached in weights_dir.glob("DRCT*.pth"):
        return cached
    downloaded = hf_hub_download(
        repo_id="ndkhanh95/DRCT",
        filename="DRCT-L_X4.pth",
        local_dir=str(weights_dir),
    )
    return Path(downloaded)


def download_fbcnn(weights_dir: Path) -> Path:
    for cached in weights_dir.glob("fbcnn*.pth"):
        return cached
    url = "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth"
    dest = weights_dir / "fbcnn_color.pth"
    print(f"Downloading FBCNN weights from {url}...")
    import urllib.request

    urllib.request.urlretrieve(url, str(dest))
    return dest


def load_spandrel_model(weights_path: Path, device: str = "cuda") -> ImageModelDescriptor:
    model = ModelLoader().load_from_file(str(weights_path))
    assert isinstance(model, ImageModelDescriptor)
    model = model.to(torch.device(device)).eval()
    return model


def run_model(model: ImageModelDescriptor, img: Image.Image, device: str = "cuda") -> Image.Image:
    w, h = img.size
    if max(h, w) > MAX_INPUT_DIM:
        ratio = MAX_INPUT_DIM / max(h, w)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    tensor = TF.to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
    return TF.to_pil_image(output.squeeze(0).clamp(0, 1).cpu())


# --- Image processing ---


def dejpeg_and_sr(
    img: Image.Image,
    fbcnn_model: ImageModelDescriptor,
    drct_model: ImageModelDescriptor,
    min_size: int = MIN_SR_SIZE,
    device: str = "cuda",
) -> tuple[Image.Image, int]:
    """FBCNN dejpeg → DRCT multi-pass SR.

    Returns (processed_image, sr_passes).
    """
    # Step 1: FBCNN dejpeg (always run — even large images may have JPEG artifacts)
    img = run_model(fbcnn_model, img, device)

    # Step 2: DRCT multi-pass SR (only if below min_size)
    passes = 0
    while min(img.size) < min_size and passes < MAX_SR_PASSES:
        img = run_model(drct_model, img, device)
        passes += 1

    return img, passes


def enhance(img_rgb: np.ndarray) -> np.ndarray:
    """Grayscale + histogram stretch + unsharp masking."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo = np.percentile(gray, 1)
    hi = np.percentile(gray, 99)
    if hi > lo:
        gray = (gray - lo) / (hi - lo) * 255
    gray = np.clip(gray, 0, 255)
    blur = cv2.GaussianBlur(gray, (0, 0), 5)
    sharp = gray + 1.5 * (gray - blur)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def variance_mask(
    gray: np.ndarray,
    win: int = 31,
    morph_size: int = 11,
    close_iter: int = 5,
    open_iter: int = 2,
    pre_blur: float = 3,
) -> np.ndarray:
    """Local variance + convex hull segmentation."""
    g = gray.astype(np.float32)
    if pre_blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), pre_blur)

    mean = cv2.blur(g, (win, win))
    mean_sq = cv2.blur(g**2, (win, win))
    var = np.clip(mean_sq - mean**2, 0, None)

    var_norm = np.sqrt(var)
    mx = var_norm.max()
    if mx > 0:
        var_norm = var_norm / mx * 255
    var_u8 = var_norm.astype(np.uint8)

    _, mask = cv2.threshold(var_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(largest)
        cv2.drawContours(result, [hull], -1, 255, -1)

    return result


# --- Main ---


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser(),
    ),
    output_dir: Path = typer.Option(
        Path("~/scratch/animalclef-2026/artifacts/turtle-enhanced-v2").expanduser(),
    ),
    weights_dir: Path = typer.Option(
        Path("~/scratch/animalclef-2026/artifacts/sr-weights").expanduser(),
    ),
    target_size: int = typer.Option(TARGET_SIZE),
    chunk: int = typer.Option(0, help="Array task index (0-based)"),
    num_chunks: int = typer.Option(1, help="Total number of array tasks"),
    device: str = typer.Option("cuda"),
):
    """Full pipeline: FBCNN → DRCT → enhance → mask for all turtle images."""
    meta = pd.read_csv(data_root / "metadata.csv")
    turtles = meta[meta["dataset"] == "SeaTurtleID2022"].copy()
    turtles = turtles.sort_values("image_id").reset_index(drop=True)
    print(f"Total turtle images: {len(turtles)}")

    # Partition
    chunk_size = (len(turtles) + num_chunks - 1) // num_chunks
    start = chunk * chunk_size
    end = min(start + chunk_size, len(turtles))
    chunk_df = turtles.iloc[start:end]
    print(f"Chunk {chunk}/{num_chunks}: images {start}-{end} ({len(chunk_df)} images)")

    if len(chunk_df) == 0:
        print("Nothing to process.")
        return

    # Load models
    weights_dir.mkdir(parents=True, exist_ok=True)
    print("Loading FBCNN...")
    fbcnn = load_spandrel_model(download_fbcnn(weights_dir), device)
    print("Loading DRCT...")
    drct = load_spandrel_model(download_drct(weights_dir), device)
    print("Models loaded.")

    output_dir = Path(output_dir)
    stats = {
        "total": 0,
        "sr_passes_0": 0,
        "sr_passes_1": 0,
        "sr_passes_2": 0,
        "sr_passes_3": 0,
        "errors": 0,
    }

    for _, row in tqdm(chunk_df.iterrows(), total=len(chunk_df), desc=f"chunk {chunk}"):
        try:
            img = Image.open(data_root / row["path"]).convert("RGB")
            orig_w, orig_h = img.size

            # FBCNN dejpeg + DRCT SR
            processed, n_passes = dejpeg_and_sr(img, fbcnn, drct, device=device)

            # Resize to target
            processed = processed.resize((target_size, target_size), Image.LANCZOS)
            img_np = np.array(processed)

            # Grayscale enhance
            gray_enhanced = enhance(img_np)

            # Variance mask
            mask = variance_mask(gray_enhanced)

            # Output path
            rel = Path(row["path"])
            parts = rel.parts
            sea_idx = next(i for i, p in enumerate(parts) if p == "SeaTurtleID2022")
            sub_parts = parts[sea_idx + 1 :]
            stem = Path(sub_parts[-1]).stem
            sample_dir = output_dir / Path(*sub_parts[:-1]) / stem
            sample_dir.mkdir(parents=True, exist_ok=True)

            gray_rgb = cv2.cvtColor(gray_enhanced, cv2.COLOR_GRAY2RGB)
            Image.fromarray(gray_rgb).save(sample_dir / "rgb.png")
            Image.fromarray(mask).save(sample_dir / "mask.png")

            stats["total"] += 1
            stats[f"sr_passes_{n_passes}"] += 1

        except Exception as e:
            print(f"  Error: {row['image_id']}: {e}")
            stats["errors"] += 1

    print(f"\nDone: {stats['total']} images")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    stats_path = output_dir / f"stats_chunk{chunk:02d}.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    app()
