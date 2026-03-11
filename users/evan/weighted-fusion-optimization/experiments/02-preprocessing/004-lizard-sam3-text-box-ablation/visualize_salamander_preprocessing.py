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
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return repo_root


REPO_ROOT = _add_repo_src_to_path()
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_CONTROL_CONFIG = EXPERIMENT_DIR / "configs" / "control-raw.yaml"
DEFAULT_SAM3_CONFIG = EXPERIMENT_DIR / "configs" / "lizard-sam3-mask-crop-text-box.yaml"
DEFAULT_CONTROL_CLUSTERS = (
    EXPERIMENT_DIR
    / "artifacts"
    / "control-raw"
    / "SalamanderID2025"
    / "clusters.csv"
)
DEFAULT_SAM3_CLUSTERS = (
    EXPERIMENT_DIR
    / "artifacts"
    / "lizard-sam3-mask-crop-text-box"
    / "SalamanderID2025"
    / "clusters.csv"
)

from animalclef_pipeline.config import load_config  # noqa: E402
from animalclef_pipeline.preprocess import (  # noqa: E402
    build_dataset_pre_transform,
    resolve_segmentation_backend_for_mode,
    resolve_preprocess_mode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample Salamander images and save before/control/SAM3 preprocessing grids "
            "for experiment 004 visual diagnosis."
        )
    )
    parser.add_argument(
        "data_root",
        nargs="?",
        default="~/scratch/animalclef2026",
        help="Path to AnimalCLEF2026 data root (default: ~/scratch/animalclef2026)",
    )
    parser.add_argument(
        "--dataset",
        default="SalamanderID2025",
        help="Dataset name to visualize (default: SalamanderID2025).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Metadata split filter (train/val/test/all). Default: test.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=9,
        help="Number of images to sample (default: 9).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42).",
    )
    parser.add_argument(
        "--control-config",
        default=str(DEFAULT_CONTROL_CONFIG),
        help=f"Path to control config (default: {DEFAULT_CONTROL_CONFIG}).",
    )
    parser.add_argument(
        "--sam3-config",
        default=str(DEFAULT_SAM3_CONFIG),
        help=f"Path to SAM3 config (default: {DEFAULT_SAM3_CONFIG}).",
    )
    parser.add_argument(
        "--control-clusters",
        default=str(DEFAULT_CONTROL_CLUSTERS),
        help="Optional control clusters.csv for label annotation and diff-focused sampling.",
    )
    parser.add_argument(
        "--sam3-clusters",
        default=str(DEFAULT_SAM3_CLUSTERS),
        help="Optional SAM3 clusters.csv for label annotation and diff-focused sampling.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(EXPERIMENT_DIR / "visualizations"),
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

    subset["image_id_str"] = subset["image_id"].astype(str)
    return subset


def load_cluster_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    required = {"image_id", "cluster"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return {str(row.image_id): str(row.cluster) for row in df.itertuples(index=False)}


def sample_images(
    meta_df: pd.DataFrame,
    data_root: Path,
    *,
    n: int,
    seed: int | None,
    preferred_ids: set[str] | None = None,
) -> list[dict]:
    if n < 1:
        raise ValueError("--n must be >= 1.")

    preferred_ids = preferred_ids or set()
    preferred_df = meta_df.loc[meta_df["image_id_str"].isin(preferred_ids)].copy()
    other_df = meta_df.loc[~meta_df["image_id_str"].isin(preferred_ids)].copy()

    rng_seed = seed
    shuffled_parts: list[pd.DataFrame] = []
    if not preferred_df.empty:
        shuffled_parts.append(preferred_df.sample(frac=1.0, random_state=rng_seed))
    if not other_df.empty:
        second_seed = None if rng_seed is None else rng_seed + 1
        shuffled_parts.append(other_df.sample(frac=1.0, random_state=second_seed))

    ordered = pd.concat(shuffled_parts, axis=0) if shuffled_parts else meta_df.iloc[0:0]

    picked: list[dict] = []
    for row in ordered.itertuples(index=False):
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
            f"Could only load {len(picked)} images, need {n}. "
            "Check metadata paths and data availability."
        )
    return picked


def build_transform_from_config(
    config_path: Path,
    dataset: str,
) -> tuple[object | None, str, str]:
    # Always force GPU execution for this diagnostic script.
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("CUDA is required, but PyTorch could not be imported.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script, but no CUDA device is available.")

    cfg = load_config(config_path)
    cfg.runtime.device = "cuda"
    cfg.preprocessing.seg_device = "0"

    mode = resolve_preprocess_mode(cfg.preprocessing, dataset)
    pre_transform = build_dataset_pre_transform(
        cfg.preprocessing,
        dataset,
        runtime_device=cfg.runtime.device,
    )
    backend = resolve_segmentation_backend_for_mode(cfg.preprocessing, mode) or "none"
    return pre_transform, mode, backend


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
        changed = out_img.size != before_img.size or not np.array_equal(before_arr, after_arr)
        if changed:
            changed_count += 1
        else:
            unchanged_ids.append(str(item["image_id"]))

        new_item = dict(item)
        new_item["image"] = out_img
        transformed.append(new_item)

    return transformed, changed_count, unchanged_ids


def short_cluster(label: str | None) -> str:
    if not label:
        return "NA"
    raw = str(label)
    if "_" in raw:
        return raw.rsplit("_", maxsplit=1)[-1]
    return raw


def save_grid(
    items: list[dict],
    out_path: Path,
    *,
    title: str,
    cluster_key: str | None = None,
) -> None:
    plt.style.use("seaborn-v0_8-white")
    n = len(items)
    ncols = 3 if n >= 3 else n
    nrows = int(math.ceil(n / max(1, ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), dpi=220)
    fig.patch.set_facecolor("white")

    axes_arr = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_arr):
        if idx >= n:
            ax.axis("off")
            continue
        item = items[idx]
        ax.imshow(item["image"])
        label = f"id {item['image_id']} | {item['split']}"
        if cluster_key is not None:
            label = f"{label}\ncl={short_cluster(item.get(cluster_key))}"
        ax.set_title(label, fontsize=9, pad=6)
        ax.axis("off")

    fig.suptitle(title, fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_triptych_grid(
    before: list[dict],
    control: list[dict],
    sam3: list[dict],
    out_path: Path,
    *,
    control_mode: str,
    sam3_mode: str,
) -> None:
    if not (len(before) == len(control) == len(sam3)):
        raise ValueError("Triptych inputs must have identical lengths.")

    n = len(before)
    plt.style.use("seaborn-v0_8-white")
    fig, axes = plt.subplots(n, 3, figsize=(13, max(3.8 * n, 4.0)), dpi=220)
    fig.patch.set_facecolor("white")
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n):
        b = before[i]
        c = control[i]
        s = sam3[i]

        axes[i, 0].imshow(b["image"])
        axes[i, 0].set_title(
            f"Raw\nid {b['image_id']} | {b['split']}",
            fontsize=8,
            pad=5,
        )
        axes[i, 0].axis("off")

        axes[i, 1].imshow(c["image"])
        axes[i, 1].set_title(
            f"Control ({control_mode})\ncl={short_cluster(c.get('control_cluster'))}",
            fontsize=8,
            pad=5,
        )
        axes[i, 1].axis("off")

        axes[i, 2].imshow(s["image"])
        axes[i, 2].set_title(
            f"SAM3 ({sam3_mode})\ncl={short_cluster(s.get('sam3_cluster'))}",
            fontsize=8,
            pad=5,
        )
        axes[i, 2].axis("off")

    fig.suptitle("Salamander Visual Diagnosis: Raw vs Control vs SAM3", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    control_config = Path(args.control_config).expanduser().resolve()
    sam3_config = Path(args.sam3_config).expanduser().resolve()
    if not control_config.exists():
        raise FileNotFoundError(f"Control config not found: {control_config}")
    if not sam3_config.exists():
        raise FileNotFoundError(f"SAM3 config not found: {sam3_config}")

    meta_df = load_dataset_metadata(data_root, dataset=args.dataset, split=args.split)

    control_clusters = load_cluster_map(Path(args.control_clusters).expanduser().resolve())
    sam3_clusters = load_cluster_map(Path(args.sam3_clusters).expanduser().resolve())
    cluster_diff_ids = {
        image_id
        for image_id in sorted(set(control_clusters) & set(sam3_clusters))
        if control_clusters.get(image_id) != sam3_clusters.get(image_id)
    }

    sampled = sample_images(
        meta_df,
        data_root,
        n=int(args.n),
        seed=args.seed,
        preferred_ids=cluster_diff_ids,
    )
    for item in sampled:
        image_id = str(item["image_id"])
        item["control_cluster"] = control_clusters.get(image_id)
        item["sam3_cluster"] = sam3_clusters.get(image_id)

    control_tf, control_mode, control_backend = build_transform_from_config(
        control_config,
        dataset=args.dataset,
    )
    sam3_tf, sam3_mode, sam3_backend = build_transform_from_config(
        sam3_config,
        dataset=args.dataset,
    )

    control_images, control_changed, control_unchanged = apply_transform(sampled, control_tf)
    sam3_images, sam3_changed, sam3_unchanged = apply_transform(sampled, sam3_tf)

    dataset_prefix = str(args.dataset).lower().replace(" ", "-")
    before_path = out_dir / f"{dataset_prefix}_before_grid.png"
    control_path = out_dir / f"{dataset_prefix}_after_control_{control_mode}_grid.png"
    sam3_path = out_dir / f"{dataset_prefix}_after_sam3_{sam3_mode}_grid.png"
    triptych_path = out_dir / f"{dataset_prefix}_raw_control_sam3_triptych.png"

    save_grid(sampled, before_path, title=f"{args.dataset} Sample (Before preprocessing)")
    save_grid(
        control_images,
        control_path,
        title=f"{args.dataset} Sample (Control config: {control_mode})",
        cluster_key="control_cluster",
    )
    save_grid(
        sam3_images,
        sam3_path,
        title=f"{args.dataset} Sample (SAM3 config: {sam3_mode})",
        cluster_key="sam3_cluster",
    )
    save_triptych_grid(
        sampled,
        control_images,
        sam3_images,
        triptych_path,
        control_mode=control_mode,
        sam3_mode=sam3_mode,
    )

    print(f"Saved: {before_path}")
    print(f"Saved: {control_path}")
    print(f"Saved: {sam3_path}")
    print(f"Saved: {triptych_path}")
    print(f"Dataset/split: {args.dataset}/{args.split}")
    print(f"Sample size: {len(sampled)}")
    print(f"Control config: {control_config}")
    print(f"SAM3 config: {sam3_config}")
    print(f"Control mode/backend: {control_mode}/{control_backend}")
    print(f"SAM3 mode/backend: {sam3_mode}/{sam3_backend}")
    print("Runtime device: cuda")
    print("Segmentation device: 0")
    print(f"Cluster diff pool size (intersection): {len(cluster_diff_ids)}")
    print(f"Control changed images: {control_changed}/{len(sampled)}")
    print(f"SAM3 changed images: {sam3_changed}/{len(sampled)}")
    if control_unchanged:
        print(f"Control unchanged image_ids ({len(control_unchanged)}): {', '.join(control_unchanged)}")
    if sam3_unchanged:
        print(f"SAM3 unchanged image_ids ({len(sam3_unchanged)}): {', '.join(sam3_unchanged)}")


if __name__ == "__main__":
    main()
