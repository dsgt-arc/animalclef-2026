"""Before/after gallery of SR'd turtle images.

Shows a grid of original (resized to 256px) vs SR output for quick visual QA.
Stratified by resolution bucket and orientation. No GPU needed — just reads
the SR outputs and originals.

Output: artifacts/exploration/sr_before_after.png

Usage:
    python scripts/gallery_sr_before_after.py
    # or via sbatch for scratch access:
    sbatch jobs/run-script-cpu.sbatch scripts/gallery_sr_before_after.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

EXP_DIR = Path(__file__).parents[1]
DATA_ROOT = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()
SR_DIR = Path("~/scratch/animalclef-2026/artifacts/sr-turtles").expanduser()
OUTPUT_DIR = EXP_DIR / "artifacts/exploration"

# Resolution buckets to sample from
BUCKETS = [
    ("< 32px", 0, 32),
    ("32-64px", 32, 64),
    ("64-128px", 64, 128),
    ("128-256px", 128, 256),
]

COLS_PER_BUCKET = 5  # images per bucket
DISPLAY_SIZE = 256


def load_manifest() -> pd.DataFrame:
    """Load and merge all chunk manifests."""
    chunks = sorted(SR_DIR.glob("manifest_chunk*.csv"))
    if not chunks:
        raise FileNotFoundError(f"No manifest files found in {SR_DIR}")
    dfs = [pd.read_csv(c) for c in chunks]
    manifest = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(manifest)} SR records from {len(chunks)} chunks")
    return manifest


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    # Select examples: sample from each resolution bucket
    samples_per_bucket = []
    for label, lo, hi in BUCKETS:
        bucket = manifest[
            (manifest["original_shorter"] >= lo) & (manifest["original_shorter"] < hi)
        ]
        if len(bucket) == 0:
            print(f"  {label}: no images")
            continue
        n = min(COLS_PER_BUCKET, len(bucket))
        sampled = bucket.sample(n=n, random_state=42)
        for _, row in sampled.iterrows():
            samples_per_bucket.append({**row.to_dict(), "bucket": label})
        print(f"  {label}: {n} samples (from {len(bucket)} total)")

    if not samples_per_bucket:
        print("No samples found!")
        return

    # Group by bucket for rows
    from collections import OrderedDict

    by_bucket = OrderedDict()
    for s in samples_per_bucket:
        by_bucket.setdefault(s["bucket"], []).append(s)

    n_rows = len(by_bucket)
    n_cols = COLS_PER_BUCKET

    # 2 sub-rows per bucket: original on top, SR below
    fig, axes = plt.subplots(
        n_rows * 2,
        n_cols,
        figsize=(3 * n_cols, 3 * n_rows * 2),
    )
    if n_rows * 2 == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    fig.suptitle(
        "SeaTurtleID2022: Before (top) vs After SR (bottom) — DRCT-L x4 multi-pass",
        fontsize=14,
        y=1.01,
    )

    for row_idx, (bucket_label, samples) in enumerate(by_bucket.items()):
        orig_row = row_idx * 2
        sr_row = row_idx * 2 + 1

        for col_idx in range(n_cols):
            ax_orig = axes[orig_row, col_idx]
            ax_sr = axes[sr_row, col_idx]

            if col_idx >= len(samples):
                ax_orig.axis("off")
                ax_sr.axis("off")
                continue

            s = samples[col_idx]

            # Load original
            orig_path = Path(s["original_path"])
            if orig_path.exists():
                orig_img = Image.open(orig_path).convert("RGB")
                orig_display = orig_img.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.NEAREST)
                ax_orig.imshow(np.array(orig_display))
            else:
                ax_orig.text(0.5, 0.5, "missing", ha="center", va="center")

            orig_size = f"{int(s['original_w'])}x{int(s['original_h'])}"
            ax_orig.set_title(
                f"{orig_size}\n({int(s['original_shorter'])}px short)",
                fontsize=8,
            )
            ax_orig.axis("off")

            # Load SR
            sr_path = Path(s["sr_path"])
            if sr_path.exists():
                sr_img = Image.open(sr_path).convert("RGB")
                sr_display = sr_img.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.LANCZOS)
                ax_sr.imshow(np.array(sr_display))
            else:
                ax_sr.text(0.5, 0.5, "missing", ha="center", va="center")

            sr_size = f"{int(s['sr_w'])}x{int(s['sr_h'])}"
            passes = int(s["sr_passes"])
            ax_sr.set_title(
                f"SR: {sr_size} ({passes} pass{'es' if passes != 1 else ''})", fontsize=8
            )
            ax_sr.axis("off")

            # Bucket label on leftmost column
            if col_idx == 0:
                ax_orig.set_ylabel(
                    f"{bucket_label}\nOriginal",
                    fontsize=10,
                    rotation=0,
                    labelpad=70,
                    va="center",
                )
                ax_sr.set_ylabel("SR", fontsize=10, rotation=0, labelpad=70, va="center")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "sr_before_after.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
