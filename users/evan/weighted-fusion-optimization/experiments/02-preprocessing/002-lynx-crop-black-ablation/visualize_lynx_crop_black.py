#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def _add_repo_src_to_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


_add_repo_src_to_path()

from animalclef_pipeline.preprocess.crop import CropBlackBorders  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Randomly sample 9 Lynx images and save before/after crop_black 3x3 grids."
        )
    )
    parser.add_argument(
        "data_root",
        nargs="?",
        default="~/scratch/animalclef2026",
        help="Path to AnimalCLEF2026 data root (default: ~/scratch/animalclef2026)",
    )
    return parser.parse_args()


def load_lynx_metadata(data_root: Path) -> pd.DataFrame:
    metadata_path = data_root / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at: {metadata_path}")

    meta = pd.read_csv(metadata_path)
    required = {"dataset", "path", "image_id", "split"}
    missing = sorted(required - set(meta.columns))
    if missing:
        raise ValueError(f"metadata.csv missing required columns: {missing}")

    lynx = meta.loc[meta["dataset"].astype(str) == "LynxID2025"].copy()
    if lynx.empty:
        raise RuntimeError("No LynxID2025 rows found in metadata.csv.")
    return lynx


def sample_lynx_images(lynx_meta: pd.DataFrame, data_root: Path, n: int = 9) -> list[dict]:
    rows = lynx_meta.sample(frac=1.0).itertuples(index=False)
    picked: list[dict] = []
    for row in rows:
        img_path = data_root / str(row.path)
        if not img_path.exists():
            continue
        try:
            with Image.open(img_path) as img:
                picked.append(
                    {
                        "image": img.convert("RGB"),
                        "image_id": str(row.image_id),
                        "split": str(row.split),
                    }
                )
        except Exception:
            continue
        if len(picked) >= n:
            break

    if len(picked) < n:
        raise RuntimeError(
            f"Could only load {len(picked)} Lynx images, need {n}. "
            "Check dataset files and metadata paths."
        )
    return picked


def save_grid(items: list[dict], out_path: Path, title: str) -> None:
    plt.style.use("seaborn-v0_8-white")
    fig, axes = plt.subplots(3, 3, figsize=(12, 12), dpi=220)
    fig.patch.set_facecolor("white")

    for ax, item in zip(axes.flat, items):
        ax.imshow(item["image"])
        ax.set_title(f"id {item['image_id']} | {item['split']}", fontsize=9, pad=6)
        ax.axis("off")

    fig.suptitle(title, fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()

    lynx_meta = load_lynx_metadata(data_root)
    sampled = sample_lynx_images(lynx_meta, data_root, n=9)

    crop = CropBlackBorders(threshold=8, padding=0)
    cropped = [
        {
            "image": crop(item["image"]),
            "image_id": item["image_id"],
            "split": item["split"],
        }
        for item in sampled
    ]

    vis_dir = Path(__file__).resolve().parent / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    before_path = vis_dir / "lynx_before_crop_black_grid.png"
    after_path = vis_dir / "lynx_after_crop_black_grid.png"

    save_grid(
        sampled,
        before_path,
        title="Lynx Random Sample (Before crop_black)",
    )
    save_grid(
        cropped,
        after_path,
        title="Lynx Random Sample (After crop_black)",
    )

    print(f"Saved: {before_path}")
    print(f"Saved: {after_path}")
    print("Re-run the script to overwrite with a new random sample.")


if __name__ == "__main__":
    main()

