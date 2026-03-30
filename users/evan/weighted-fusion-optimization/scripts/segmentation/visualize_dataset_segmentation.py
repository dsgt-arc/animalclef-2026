#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def _add_repo_src_to_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return repo_root


REPO_ROOT = _add_repo_src_to_path()

from animalclef_pipeline.config import PreprocessingConfig, load_config  # noqa: E402
from animalclef_pipeline.preprocess import (  # noqa: E402
    build_dataset_pre_transform,
    resolve_preprocess_mode,
    resolve_segmentation_backend_for_mode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visual QA for dataset-specific segmentation-backed preprocessing."
    )
    parser.add_argument(
        "data_root",
        nargs="?",
        default="~/scratch/animalclef2026",
        help="Path to AnimalCLEF2026 data root (default: ~/scratch/animalclef2026)",
    )
    parser.add_argument(
        "--dataset",
        default="SeaTurtleID2022",
        help="Dataset to visualize (default: SeaTurtleID2022).",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Metadata split filter: train | val | test | all (default: train).",
    )
    parser.add_argument(
        "--image-id",
        default=None,
        help="Optional image_id to visualize instead of random sampling.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=8,
        help="Number of images to sample (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional pipeline config to load before building the preprocessing transform.",
    )
    parser.add_argument(
        "--mode",
        default="sam3_masked_rgb_square_pad_fullframe",
        help=(
            "Preprocessing mode to visualize. Ignored only if the loaded config already "
            "pins the dataset mode and you do not want to override it."
        ),
    )
    parser.add_argument(
        "--seg-device",
        default="0",
        help='Segmentation device: "cpu" or GPU id like "0" (default: 0).',
    )
    parser.add_argument(
        "--sam3-model-id",
        default="facebook/sam3",
        help=(
            "SAM3 model id or local model directory. Useful for offline visual QA "
            "when the model is already cached on disk."
        ),
    )
    parser.add_argument(
        "--seg-min-mask-area-ratio",
        type=float,
        default=0.0005,
        help="Reject masks smaller than this image-area ratio (default: 0.0005).",
    )
    parser.add_argument(
        "--seg-crop-margin-frac",
        type=float,
        default=0.08,
        help="Crop margin fraction for mask-crop variants (default: 0.08).",
    )
    parser.add_argument(
        "--seg-background-value",
        type=int,
        default=0,
        help="Background fill value for masked outputs (default: 0).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "scripts" / "segmentation" / "visualizations"),
        help="Output directory for visualization PNGs.",
    )
    return parser.parse_args()


def load_dataset_metadata(data_root: Path, dataset: str, split: str) -> pd.DataFrame:
    metadata_path = data_root / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at: {metadata_path}")

    meta = pd.read_csv(metadata_path)
    required = {"dataset", "path", "image_id", "split"}
    missing = sorted(required - set(meta.columns))
    if missing:
        raise ValueError(f"metadata.csv missing required columns: {missing}")

    subset = meta.loc[meta["dataset"].astype(str) == str(dataset)].copy()
    if subset.empty:
        raise RuntimeError(f"No rows found for dataset='{dataset}' in metadata.csv.")

    split_norm = str(split).strip().lower()
    if split_norm and split_norm != "all":
        subset = subset.loc[subset["split"].astype(str).str.lower() == split_norm].copy()
        if subset.empty:
            raise RuntimeError(f"No rows left for dataset='{dataset}' and split='{split_norm}'.")

    return subset


def sample_images(
    meta_df: pd.DataFrame,
    data_root: Path,
    *,
    n: int,
    seed: int | None,
    image_id: str | None = None,
) -> list[dict]:
    if n < 1:
        raise ValueError("--n must be >= 1.")

    selected_df = meta_df
    if image_id:
        selected_df = meta_df.loc[meta_df["image_id"].astype(str) == str(image_id)].copy()
        if selected_df.empty:
            raise RuntimeError(f"No rows found for image_id='{image_id}'.")

    rows = selected_df.sample(frac=1.0, random_state=seed).itertuples(index=False)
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
                        "path": str(row.path),
                    }
                )
        except Exception:
            continue
        if len(picked) >= n:
            break

    if len(picked) < n:
        raise RuntimeError(
            f"Could only load {len(picked)} images, need {n}. Check metadata paths and data availability."
        )
    return picked


def build_preprocessing_config(args: argparse.Namespace) -> tuple[PreprocessingConfig, str, str]:
    if args.config:
        cfg = load_config(Path(args.config).expanduser().resolve())
        cfg.preprocessing.seg_device = str(args.seg_device)
        cfg.preprocessing.sam3_model_id = str(args.sam3_model_id)
        cfg.preprocessing.seg_min_mask_area_ratio = float(args.seg_min_mask_area_ratio)
        cfg.preprocessing.seg_crop_margin_frac = float(args.seg_crop_margin_frac)
        cfg.preprocessing.seg_background_value = int(args.seg_background_value)
        if args.mode:
            cfg.preprocessing.dataset_modes[str(args.dataset)] = str(args.mode)
        prep_cfg = cfg.preprocessing
    else:
        prep_cfg = PreprocessingConfig(
            default_mode="none",
            dataset_modes={str(args.dataset): str(args.mode)},
            seg_backend="sam3",
            seg_device=str(args.seg_device),
            sam3_model_id=str(args.sam3_model_id),
            seg_background_value=int(args.seg_background_value),
            seg_crop_margin_frac=float(args.seg_crop_margin_frac),
            seg_min_mask_area_ratio=float(args.seg_min_mask_area_ratio),
        )

    mode = resolve_preprocess_mode(prep_cfg, str(args.dataset))
    backend = resolve_segmentation_backend_for_mode(prep_cfg, mode) or "none"
    runtime_device = "cpu" if str(args.seg_device).strip().lower() == "cpu" else "cuda"
    return prep_cfg, mode, runtime_device if backend != "none" else "cpu"


def apply_transform(items: list[dict], pre_transform: object | None) -> tuple[list[dict], int, list[str]]:
    transformed: list[dict] = []
    changed_count = 0
    unchanged_ids: list[str] = []

    for item in items:
        before_img = item["image"]
        out_img = before_img.copy() if pre_transform is None else pre_transform(before_img)
        if not isinstance(out_img, Image.Image):
            out_img = before_img.copy()
        out_img = out_img.convert("RGB")

        before_arr = np.asarray(before_img, dtype=np.uint8)
        after_arr = np.asarray(out_img, dtype=np.uint8)
        changed = before_img.size != out_img.size or not np.array_equal(before_arr, after_arr)
        if changed:
            changed_count += 1
        else:
            unchanged_ids.append(item["image_id"])

        transformed.append(
            {
                "before": before_img,
                "after": out_img,
                "image_id": item["image_id"],
                "split": item["split"],
                "path": item["path"],
                "changed": changed,
            }
        )
    return transformed, changed_count, unchanged_ids


def save_before_after_grid(items: list[dict], out_path: Path, *, dataset: str, mode: str) -> None:
    rows = len(items)
    fig, axes = plt.subplots(rows, 2, figsize=(10, max(3.0, rows * 2.8)), dpi=220)
    fig.patch.set_facecolor("white")
    if rows == 1:
        axes = np.array([axes])

    for row_axes, item in zip(axes, items):
        row_axes[0].imshow(item["before"])
        row_axes[0].set_title(f"{item['image_id']} | before", fontsize=9, pad=4)
        row_axes[0].axis("off")

        row_axes[1].imshow(item["after"])
        suffix = "changed" if item["changed"] else "unchanged"
        row_axes[1].set_title(f"{item['image_id']} | after | {suffix}", fontsize=9, pad=4)
        row_axes[1].axis("off")

    fig.suptitle(f"{dataset} segmentation QA | mode={mode}", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _slug(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "-" for ch in str(value)).strip("-")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    dataset = str(args.dataset)

    meta_df = load_dataset_metadata(data_root, dataset=dataset, split=args.split)
    sampled = sample_images(
        meta_df,
        data_root,
        n=int(args.n),
        seed=args.seed,
        image_id=args.image_id,
    )
    prep_cfg, mode, runtime_device = build_preprocessing_config(args)
    backend = resolve_segmentation_backend_for_mode(prep_cfg, mode) or "none"
    pre_transform = build_dataset_pre_transform(
        prep_cfg,
        dataset,
        runtime_device=runtime_device,
    )

    transformed, changed_count, unchanged_ids = apply_transform(sampled, pre_transform)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_path = out_dir / f"{_slug(dataset)}_{_slug(mode)}_segmentation_pairs.png"
    save_before_after_grid(transformed, out_path, dataset=dataset, mode=mode)

    print(f"Saved: {out_path}")
    print(f"Dataset: {dataset}")
    print(f"Mode: {mode}")
    print(f"Segmentation backend: {backend}")
    print(f"Runtime device: {runtime_device}")
    if backend == "sam3":
        print(f"SAM3 model id: {prep_cfg.sam3_model_id}")
    print(f"Changed images: {changed_count}/{len(transformed)}")
    if unchanged_ids:
        print(f"Unchanged image_ids ({len(unchanged_ids)}): {', '.join(unchanged_ids)}")


if __name__ == "__main__":
    main()
