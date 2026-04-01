"""Phase 3: Benchmark DRCT-L SR quality on SeaTurtleID2022 with multiple degradations.

Takes ~200 high-res turtle images (>256px), degrades them to target sizes using
various degradation models, applies DRCT x4 SR (multi-pass if needed), and
measures PSNR/SSIM against the original.

Degradation types:
  - bicubic: clean downscale (what DRCT was trained on)
  - jpeg: bicubic downscale + JPEG compression (quality 50)
  - jpeg_heavy: bicubic downscale + heavy JPEG (quality 20)
  - blur: Gaussian blur (sigma=2) + bicubic downscale
  - blur_jpeg: Gaussian blur + bicubic downscale + JPEG compression
  - noise: bicubic downscale + Gaussian noise (sigma=25/255)

Target sizes: 32px, 64px, 128px (shorter side)

Output:
  artifacts/benchmark/
    results.csv           — per-image metrics
    summary.csv           — aggregated per-degradation, per-target-size
    sample_grid.png       — visual comparison grid

Usage:
    sbatch jobs/benchmark.sbatch
    # or directly:
    python scripts/benchmark_sr.py
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
import typer
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from spandrel import ImageModelDescriptor, ModelLoader
from tqdm import tqdm

app = typer.Typer()

MAX_INPUT_DIM = 1024
MAX_SR_PASSES = 3

# Degradation definitions
DEGRADATIONS = {
    "bicubic": {"desc": "Clean bicubic downscale (DRCT training distribution)"},
    "jpeg": {"desc": "Bicubic downscale + JPEG quality 50"},
    "jpeg_heavy": {"desc": "Bicubic downscale + JPEG quality 20"},
    "blur": {"desc": "Gaussian blur (σ=2) + bicubic downscale"},
    "blur_jpeg": {"desc": "Gaussian blur (σ=2) + bicubic downscale + JPEG quality 50"},
    "noise": {"desc": "Bicubic downscale + Gaussian noise (σ=25/255)"},
}

TARGET_SIZES = [32, 64, 128]


def download_weights(weights_dir: Path) -> Path:
    weights_dir.mkdir(parents=True, exist_ok=True)
    for cached in weights_dir.glob("*.pth"):
        print(f"Using cached weights: {cached}")
        return cached
    print("Downloading DRCT-L x4 weights...")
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


def sr_once(
    model: ImageModelDescriptor, img: Image.Image, device: str = "cuda"
) -> Image.Image:
    w, h = img.size
    if max(h, w) > MAX_INPUT_DIM:
        ratio = MAX_INPUT_DIM / max(h, w)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    tensor = TF.to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
    return TF.to_pil_image(output.squeeze(0).clamp(0, 1).cpu())


def sr_to_target(
    model: ImageModelDescriptor,
    img: Image.Image,
    min_size: int = 256,
    device: str = "cuda",
) -> tuple[Image.Image, int]:
    """Multi-pass SR until shorter side >= min_size (up to MAX_SR_PASSES)."""
    passes = 0
    while min(img.size) < min_size and passes < MAX_SR_PASSES:
        img = sr_once(model, img, device=device)
        passes += 1
    return img, passes


def degrade_image(img: Image.Image, target_size: int, method: str) -> Image.Image:
    """Degrade a high-res image to target_size using the specified method."""
    w, h = img.size
    shorter = min(w, h)
    scale = target_size / shorter
    new_w, new_h = int(w * scale), int(h * scale)

    if method == "bicubic":
        return img.resize((new_w, new_h), Image.BICUBIC)

    elif method == "jpeg":
        small = img.resize((new_w, new_h), Image.BICUBIC)
        return _jpeg_compress(small, quality=50)

    elif method == "jpeg_heavy":
        small = img.resize((new_w, new_h), Image.BICUBIC)
        return _jpeg_compress(small, quality=20)

    elif method == "blur":
        blurred = img.filter(ImageFilter.GaussianBlur(radius=2))
        return blurred.resize((new_w, new_h), Image.BICUBIC)

    elif method == "blur_jpeg":
        blurred = img.filter(ImageFilter.GaussianBlur(radius=2))
        small = blurred.resize((new_w, new_h), Image.BICUBIC)
        return _jpeg_compress(small, quality=50)

    elif method == "noise":
        small = img.resize((new_w, new_h), Image.BICUBIC)
        arr = np.array(small).astype(np.float32) / 255.0
        noise = np.random.RandomState(42).randn(*arr.shape) * (25.0 / 255.0)
        arr = np.clip(arr + noise, 0, 1)
        return Image.fromarray((arr * 255).astype(np.uint8))

    else:
        raise ValueError(f"Unknown degradation: {method}")


def _jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def compute_metrics(original: Image.Image, reconstructed: Image.Image) -> dict:
    """Compute PSNR and SSIM between original and reconstructed images.

    Resizes reconstructed to match original dimensions for fair comparison.
    """
    # Resize SR output to match original for pixel-level comparison
    if reconstructed.size != original.size:
        reconstructed = reconstructed.resize(original.size, Image.LANCZOS)

    orig_arr = np.array(original).astype(np.float64)
    recon_arr = np.array(reconstructed).astype(np.float64)

    psnr = peak_signal_noise_ratio(orig_arr, recon_arr, data_range=255)

    # SSIM on each channel, average
    ssim_vals = []
    for c in range(3):
        s = structural_similarity(orig_arr[:, :, c], recon_arr[:, :, c], data_range=255)
        ssim_vals.append(s)
    ssim = np.mean(ssim_vals)

    return {"psnr": psnr, "ssim": ssim}


def select_samples(
    data_root: Path, n_samples: int = 200, min_shorter: int = 256, seed: int = 42
) -> pd.DataFrame:
    """Select stratified sample of high-res turtle images."""
    meta = pd.read_csv(data_root / "metadata.csv")
    turtles = meta[
        (meta["dataset"] == "SeaTurtleID2022") & (meta["split"] == "train")
    ].copy()

    # Get actual sizes
    sizes = []
    for _, row in turtles.iterrows():
        img_path = data_root / row["path"]
        if img_path.exists():
            img = Image.open(img_path)
            sizes.append(min(img.size))
        else:
            sizes.append(0)
    turtles["shorter_side"] = sizes

    # Filter to high-res only
    highres = turtles[turtles["shorter_side"] >= min_shorter].copy()
    print(f"High-res turtle images (>={min_shorter}px): {len(highres)}")

    # Stratify by orientation
    orientations = ["left", "right", "topleft", "topright", "top"]
    per_orient = n_samples // len(orientations)
    selected = []
    for orient in orientations:
        subset = highres[highres["orientation"] == orient]
        n = min(per_orient, len(subset))
        if n > 0:
            selected.append(subset.sample(n=n, random_state=seed))
            print(f"  {orient}: {n} images")

    # Fill remainder from any orientation
    result = pd.concat(selected)
    remaining = n_samples - len(result)
    if remaining > 0:
        pool = highres[~highres.index.isin(result.index)]
        extra = pool.sample(n=min(remaining, len(pool)), random_state=seed)
        result = pd.concat([result, extra])

    print(f"Selected {len(result)} images total")
    return result.reset_index(drop=True)


def make_sample_grid(examples: list[dict], output_path: Path, n_rows: int = 4):
    """Create visual comparison grid: original | degraded | SR | (for each degradation)."""
    import matplotlib.pyplot as plt

    methods = list(DEGRADATIONS.keys())
    n_cols = 2 + len(methods)  # original + degraded columns + SR columns

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    # Header
    headers = ["Original", "Degraded"] + [f"SR ({m})" for m in methods]
    for j, h in enumerate(headers):
        axes[0, j].set_title(h, fontsize=8)

    for i, ex in enumerate(examples[:n_rows]):
        axes[i, 0].imshow(ex["original"])
        axes[i, 0].set_ylabel(f"{ex['target_size']}px\n{ex['orientation']}", fontsize=8)
        axes[i, 0].axis("off")

        # Show bicubic degraded as the reference degraded image
        axes[i, 1].imshow(ex["degraded_bicubic"])
        axes[i, 1].axis("off")

        for j, method in enumerate(methods):
            sr_img = ex.get(f"sr_{method}")
            if sr_img is not None:
                axes[i, 2 + j].imshow(sr_img)
                psnr = ex.get(f"psnr_{method}", 0)
                axes[i, 2 + j].set_xlabel(f"PSNR: {psnr:.1f}", fontsize=7)
            axes[i, 2 + j].axis("off")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved grid: {output_path}")
    plt.close()


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser(),
        help="Path to animal-clef-2026 data root",
    ),
    output_dir: Path = typer.Option(
        "artifacts/benchmark",
        help="Output directory for benchmark results",
    ),
    weights_dir: Path = typer.Option(
        "artifacts/weights",
        help="Directory for model weights",
    ),
    n_samples: int = typer.Option(200, help="Number of high-res images to sample"),
    min_shorter: int = typer.Option(256, help="Minimum shorter side for ground truth"),
    sr_target: int = typer.Option(256, help="Target size for multi-pass SR"),
    device: str = typer.Option("cuda", help="Device for inference"),
    save_grid: bool = typer.Option(True, help="Save visual comparison grid"),
):
    """Benchmark DRCT SR quality on turtle images with multiple degradations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.csv"

    # Load existing results for idempotency
    done_keys: set[tuple] = set()
    existing_records: list[dict] = []
    if results_path.exists():
        existing = pd.read_csv(results_path)
        existing_records = existing.to_dict("records")
        for _, r in existing.iterrows():
            done_keys.add((r["image_id"], int(r["target_size"]), r["degradation"]))
        print(
            f"Loaded {len(existing)} existing results, {len(done_keys)} unique combos done"
        )

    # Select samples (deterministic — same seed gives same selection on re-run)
    print("=== Selecting samples ===")
    samples = select_samples(data_root, n_samples=n_samples, min_shorter=min_shorter)

    # Load SR model
    print("\n=== Loading DRCT model ===")
    weights_path = download_weights(Path(weights_dir))
    model = load_model(weights_path, device=device)

    # Run benchmark
    total_combos = len(samples) * len(TARGET_SIZES) * len(DEGRADATIONS)
    skip_count = 0
    print(
        f"\n=== Benchmarking: {len(DEGRADATIONS)} degradations × {len(TARGET_SIZES)} sizes ==="
    )
    records = list(existing_records)
    grid_examples = []  # for visual grid
    save_every = 50  # flush to disk periodically

    new_since_save = 0
    for target_size in TARGET_SIZES:
        print(f"\n--- Target size: {target_size}px ---")

        for idx, (_, row) in enumerate(
            tqdm(samples.iterrows(), total=len(samples), desc=f"size={target_size}")
        ):
            img_path = data_root / row["path"]

            # Check if all degradations for this image+size are already done
            all_done = all(
                (row["image_id"], target_size, m) in done_keys for m in DEGRADATIONS
            )
            if all_done:
                skip_count += len(DEGRADATIONS)
                continue

            original = Image.open(img_path).convert("RGB")
            orig_shorter = min(original.size)

            # Collect for grid (one example per target size)
            grid_entry = None
            if idx == 0 and save_grid:
                grid_entry = {
                    "original": np.array(original.resize((256, 256), Image.LANCZOS)),
                    "target_size": target_size,
                    "orientation": row.get("orientation", "?"),
                }

            for method in DEGRADATIONS:
                key = (row["image_id"], target_size, method)
                if key in done_keys:
                    skip_count += 1
                    continue

                # Degrade
                degraded = degrade_image(original, target_size, method)

                # SR (multi-pass to reach sr_target)
                sr_img, n_passes = sr_to_target(
                    model, degraded, min_size=sr_target, device=device
                )

                # Compute metrics against original
                metrics = compute_metrics(original, sr_img)

                # Also compute metrics for degraded (no SR) as baseline
                baseline_metrics = compute_metrics(original, degraded)

                record = {
                    "image_id": row["image_id"],
                    "orientation": row.get("orientation", ""),
                    "original_shorter": orig_shorter,
                    "target_size": target_size,
                    "degradation": method,
                    "sr_passes": n_passes,
                    "degraded_w": degraded.size[0],
                    "degraded_h": degraded.size[1],
                    "sr_w": sr_img.size[0],
                    "sr_h": sr_img.size[1],
                    "psnr_degraded": baseline_metrics["psnr"],
                    "ssim_degraded": baseline_metrics["ssim"],
                    "psnr_sr": metrics["psnr"],
                    "ssim_sr": metrics["ssim"],
                    "psnr_gain": metrics["psnr"] - baseline_metrics["psnr"],
                    "ssim_gain": metrics["ssim"] - baseline_metrics["ssim"],
                }
                records.append(record)
                done_keys.add(key)
                new_since_save += 1

                if grid_entry is not None:
                    if method == "bicubic":
                        grid_entry["degraded_bicubic"] = np.array(
                            degraded.resize((256, 256), Image.NEAREST)
                        )
                    grid_entry[f"sr_{method}"] = np.array(
                        sr_img.resize((256, 256), Image.LANCZOS)
                    )
                    grid_entry[f"psnr_{method}"] = metrics["psnr"]

            if grid_entry is not None:
                grid_examples.append(grid_entry)

            # Periodic save
            if new_since_save >= save_every:
                pd.DataFrame(records).to_csv(results_path, index=False)
                print(f"  [checkpoint] saved {len(records)} results")
                new_since_save = 0

    if skip_count > 0:
        print(f"\nSkipped {skip_count}/{total_combos} already-computed combos")

    # Save final results
    results = pd.DataFrame(records)
    results.to_csv(results_path, index=False)
    print(f"\nSaved: {results_path} ({len(results)} rows)")

    # Aggregate summary
    summary = (
        results.groupby(["target_size", "degradation"])
        .agg(
            n=("psnr_sr", "count"),
            psnr_degraded_mean=("psnr_degraded", "mean"),
            psnr_degraded_std=("psnr_degraded", "std"),
            psnr_sr_mean=("psnr_sr", "mean"),
            psnr_sr_std=("psnr_sr", "std"),
            psnr_gain_mean=("psnr_gain", "mean"),
            ssim_degraded_mean=("ssim_degraded", "mean"),
            ssim_sr_mean=("ssim_sr", "mean"),
            ssim_gain_mean=("ssim_gain", "mean"),
            avg_passes=("sr_passes", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(f"Saved: {output_dir / 'summary.csv'}")

    # Print summary table
    print("\n=== Results Summary ===\n")
    for target_size in TARGET_SIZES:
        print(f"Target: {target_size}px")
        print(
            f"{'Degradation':<14} {'PSNR(deg)':>10} {'PSNR(SR)':>10} {'Gain':>8} {'SSIM(SR)':>10} {'Passes':>7}"
        )
        print("-" * 65)
        sub = summary[summary["target_size"] == target_size]
        for _, r in sub.iterrows():
            print(
                f"{r['degradation']:<14} "
                f"{r['psnr_degraded_mean']:>9.2f}  "
                f"{r['psnr_sr_mean']:>9.2f}  "
                f"{r['psnr_gain_mean']:>+7.2f}  "
                f"{r['ssim_sr_mean']:>9.4f}  "
                f"{r['avg_passes']:>6.1f}"
            )
        print()

    # Visual grid
    if save_grid and grid_examples:
        make_sample_grid(
            grid_examples,
            output_dir / "sample_grid.png",
            n_rows=min(len(grid_examples), len(TARGET_SIZES)),
        )

    print("Done!")


if __name__ == "__main__":
    app()
