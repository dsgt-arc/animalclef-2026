#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from PIL import Image


def _add_repo_src_to_path() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return repo_root


REPO_ROOT = _add_repo_src_to_path()

from animalclef_pipeline.config import PreprocessingConfig  # noqa: E402
from animalclef_pipeline.preprocess.segment import build_segment_pre_transform  # noqa: E402

SAM3_VIS_VARIANTS = (
    "masked_rgb",
    "masked_rgb_square_pad",
    "masked_rgb_square_pad_fullframe",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomly sample 9 Salamander images and save before/after SAM3 segmentation grids."
    )
    parser.add_argument(
        "data_root",
        nargs="?",
        default="~/scratch/animalclef2026",
        help="Path to AnimalCLEF2026 data root (default: ~/scratch/animalclef2026)",
    )
    parser.add_argument(
        "--seg-device",
        default="0",
        help='Segmentation device: "cpu" or GPU id like "0" (default: 0)',
    )
    parser.add_argument(
        "--seg-min-mask-area-ratio",
        type=float,
        default=0.0005,
        help="Reject masks smaller than this image-area ratio (default: 0.0005).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for sampling images (default: random each run).",
    )
    return parser.parse_args()


def load_salamander_metadata(data_root: Path) -> pd.DataFrame:
    metadata_path = data_root / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at: {metadata_path}")

    meta = pd.read_csv(metadata_path)
    required = {"dataset", "path", "image_id", "split"}
    missing = sorted(required - set(meta.columns))
    if missing:
        raise ValueError(f"metadata.csv missing required columns: {missing}")

    salamander = meta.loc[meta["dataset"].astype(str) == "SalamanderID2025"].copy()
    if salamander.empty:
        raise RuntimeError("No SalamanderID2025 rows found in metadata.csv.")
    return salamander


def sample_images(meta_df: pd.DataFrame, data_root: Path, n: int = 9, seed: int | None = None) -> list[dict]:
    rows = meta_df.sample(frac=1.0, random_state=seed).itertuples(index=False)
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
            f"Could only load {len(picked)} Salamander images, need {n}. "
            "Check dataset files and metadata paths."
        )
    return picked


def build_segmentation_transform(
    seg_device: str,
    *,
    variant: str,
    seg_min_mask_area_ratio: float,
) -> object:
    variant_norm = str(variant).strip().lower()
    if variant_norm == "masked_rgb":
        square_pad = False
        crop_before_square_pad = True
    elif variant_norm == "masked_rgb_square_pad":
        square_pad = True
        crop_before_square_pad = True
    elif variant_norm == "masked_rgb_square_pad_fullframe":
        square_pad = True
        crop_before_square_pad = False
    else:
        raise ValueError(f"Unsupported visualization variant: {variant}")

    cfg = PreprocessingConfig(
        seg_backend="sam3",
        seg_device=str(seg_device),
        seg_background_value=0,
        seg_crop_margin_frac=0.08,
        seg_min_mask_area_ratio=seg_min_mask_area_ratio,
    )
    runtime_device = "cpu" if str(seg_device).strip().lower() == "cpu" else "cuda"
    return build_segment_pre_transform(
        enabled=True,
        cfg=cfg,
        variant="masked_rgb",
        runtime_device=runtime_device,
        square_pad=square_pad,
        crop_before_square_pad=crop_before_square_pad,
        dataset_name="SalamanderID2025",
    )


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

    salamander_meta = load_salamander_metadata(data_root)
    sampled = sample_images(salamander_meta, data_root, n=9, seed=args.seed)

    vis_dir = Path(__file__).resolve().parent / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    before_path = vis_dir / "salamander_before_segmentation_grid.png"

    save_grid(
        sampled,
        before_path,
        title="Salamander Random Sample (Before segmentation)",
    )

    print(f"Saved: {before_path}")

    for variant in SAM3_VIS_VARIANTS:
        seg_transform = build_segmentation_transform(
            args.seg_device,
            variant=variant,
            seg_min_mask_area_ratio=float(args.seg_min_mask_area_ratio),
        )
        segmented = []
        changed_count = 0
        unchanged_ids: list[str] = []
        for item in sampled:
            out = seg_transform(item["image"])
            before = np.asarray(item["image"])
            after = np.asarray(out)
            if out.size != item["image"].size or not np.array_equal(before, after):
                changed_count += 1
            else:
                unchanged_ids.append(item["image_id"])
            segmented.append(
                {
                    "image": out,
                    "image_id": item["image_id"],
                    "split": item["split"],
                }
            )

        after_path = vis_dir / f"salamander_after_sam3_{variant}_grid.png"
        save_grid(
            segmented,
            after_path,
            title=f"Salamander Random Sample (After SAM3 {variant})",
        )
        print(f"Saved: {after_path}")
        print(f"Variant: {variant}")
        print(f"Changed images: {changed_count}/{len(sampled)}")
        if unchanged_ids:
            print(f"Unchanged image_ids ({len(unchanged_ids)}): {', '.join(unchanged_ids)}")

    print(f"Device: {args.seg_device}")
    print(f"Min mask area ratio: {args.seg_min_mask_area_ratio}")
    print("Re-run the script to overwrite with a new random sample.")


if __name__ == "__main__":
    main()
