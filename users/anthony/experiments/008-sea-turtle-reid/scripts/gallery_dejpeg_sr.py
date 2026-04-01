"""Compare SR with and without FBCNN JPEG artifact removal on tiny turtle images.

Shows: Original (tiny) | Resized (Lanczos) | DRCT only | FBCNN → DRCT | FBCNN only

Focuses on the smallest images where JPEG artifacts are most visible.

Usage:
    sbatch jobs/run-script.sbatch scripts/gallery_dejpeg_sr.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
import typer
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader

app = typer.Typer()

DATA_ROOT = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()
EXP_DIR = Path(__file__).parents[1]
OUTPUT_DIR = EXP_DIR / "artifacts/exploration/color-normalization"

MAX_INPUT_DIM = 1024
MAX_SR_PASSES = 3
DISPLAY_SIZE = 256


def download_drct(weights_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    weights_dir.mkdir(parents=True, exist_ok=True)
    for cached in weights_dir.glob("DRCT*.pth"):
        return cached
    downloaded = hf_hub_download(
        repo_id="ndkhanh95/DRCT",
        filename="DRCT-L_X4.pth",
        local_dir=str(weights_dir),
    )
    return Path(downloaded)


def download_fbcnn(weights_dir: Path) -> Path:
    """Download FBCNN weights. Try HuggingFace first, fallback to direct URL."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    for cached in weights_dir.glob("fbcnn*.pth"):
        return cached

    # FBCNN color model from GitHub releases
    url = "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth"
    dest = weights_dir / "fbcnn_color.pth"
    print(f"Downloading FBCNN weights from {url}...")
    import urllib.request

    urllib.request.urlretrieve(url, str(dest))
    print(f"Saved to {dest}")
    return dest


def load_model(weights_path: Path, device: str = "cuda") -> ImageModelDescriptor:
    model = ModelLoader().load_from_file(str(weights_path))
    assert isinstance(model, ImageModelDescriptor)
    model = model.to(torch.device(device)).eval()
    return model


def run_model(model, img: Image.Image, device: str = "cuda") -> Image.Image:
    """Run a spandrel model on a PIL image."""
    w, h = img.size
    if max(h, w) > MAX_INPUT_DIM:
        ratio = MAX_INPUT_DIM / max(h, w)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    tensor = TF.to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
    return TF.to_pil_image(output.squeeze(0).clamp(0, 1).cpu())


def sr_multipass(model, img: Image.Image, min_size: int = 256, device: str = "cuda") -> Image.Image:
    """Multi-pass SR until shorter side >= min_size."""
    passes = 0
    while min(img.size) < min_size and passes < MAX_SR_PASSES:
        img = run_model(model, img, device)
        passes += 1
    return img


@app.command()
def main(
    weights_dir: Path = typer.Option(
        Path("~/scratch/animalclef-2026/artifacts/sr-weights").expanduser(),
        help="Weights directory",
    ),
    n_samples: int = typer.Option(12, help="Number of images to show"),
    max_shorter: int = typer.Option(64, help="Only show images with shorter side <= this"),
    device: str = typer.Option("cuda", help="Device"),
):
    """Compare FBCNN + DRCT vs DRCT alone on tiny turtle images."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load metadata and find tiny images
    meta = pd.read_csv(DATA_ROOT / "metadata.csv")
    turtles = meta[(meta["dataset"] == "SeaTurtleID2022") & (meta["split"] == "train")].copy()

    # Get actual sizes
    print("Scanning image sizes...")
    sizes = []
    for _, row in turtles.iterrows():
        img_path = DATA_ROOT / row["path"]
        if img_path.exists():
            img = Image.open(img_path)
            sizes.append(min(img.size))
        else:
            sizes.append(9999)
    turtles["shorter_side"] = sizes

    tiny = turtles[turtles["shorter_side"] <= max_shorter].copy()
    print(f"Images <= {max_shorter}px: {len(tiny)}")

    if len(tiny) == 0:
        print("No images found!")
        return

    # Sample
    samples = tiny.sample(n=min(n_samples, len(tiny)), random_state=42)
    samples = samples.sort_values("shorter_side")
    print(
        f"Selected {len(samples)} images ({samples['shorter_side'].min()}-{samples['shorter_side'].max()}px)"
    )

    # Load models
    print("Loading DRCT...")
    drct_path = download_drct(weights_dir)
    drct = load_model(drct_path, device)
    print(f"  DRCT loaded: scale={drct.scale}x")

    print("Loading FBCNN...")
    fbcnn_path = download_fbcnn(weights_dir)
    fbcnn = load_model(fbcnn_path, device)
    print("  FBCNN loaded")

    # Generate gallery
    # Columns: Original (native size) | Lanczos resize | DRCT only | FBCNN→DRCT | FBCNN only
    n_rows = len(samples)
    n_cols = 5
    col_names = [
        "Original\n(native size)",
        "Lanczos\nresize",
        "DRCT\nonly",
        "FBCNN →\nDRCT",
        "FBCNN\nonly",
    ]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(
        f"JPEG Artifact Removal: FBCNN + DRCT on tiny turtles (≤{max_shorter}px)",
        fontsize=14,
        y=1.005,
    )

    for j, name in enumerate(col_names):
        axes[0, j].set_title(name, fontsize=9, fontweight="bold")

    for i, (_, row) in enumerate(samples.iterrows()):
        img_path = DATA_ROOT / row["path"]
        original = Image.open(img_path).convert("RGB")
        w, h = original.size
        shorter = min(w, h)

        print(f"  [{i + 1}/{n_rows}] {shorter}px: {row['path']}")

        # 1. Original at display size (nearest neighbor to show pixels)
        orig_display = original.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.NEAREST)

        # 2. Lanczos resize (no SR)
        lanczos = original.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)

        # 3. DRCT only (multi-pass)
        drct_result = sr_multipass(drct, original, min_size=DISPLAY_SIZE, device=device)
        drct_display = drct_result.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)

        # 4. FBCNN → DRCT
        dejpeg = run_model(fbcnn, original, device)
        fbcnn_drct_result = sr_multipass(drct, dejpeg, min_size=DISPLAY_SIZE, device=device)
        fbcnn_drct_display = fbcnn_drct_result.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)

        # 5. FBCNN only (no SR, just dejpeg + resize)
        fbcnn_display = dejpeg.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)

        images = [orig_display, lanczos, drct_display, fbcnn_drct_display, fbcnn_display]

        for j, img in enumerate(images):
            axes[i, j].imshow(np.array(img))
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_ylabel(
                    f"{shorter}px",
                    fontsize=10,
                    rotation=0,
                    labelpad=35,
                    va="center",
                )

    plt.tight_layout()
    out_path = OUTPUT_DIR / "dejpeg_sr_comparison.png"
    fig.savefig(out_path, dpi=100, bbox_inches="tight")

    import os

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\nSaved: {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    app()
