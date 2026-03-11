#!/usr/bin/env python3
from __future__ import annotations

"""
Run example:
python scripts/profile_preprocess_geometry.py \
  --config experiments/000-template/config.yaml \
  --root-dir ~/scratch/animalclef2026 \
  --output-dir artifacts/debug/preprocess-geometry \
  --split test \
  --max-images-per-group 300 \
  --shuffle \
  --seed 42
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from animalclef_pipeline.config import load_config
from animalclef_pipeline.preprocess import CropBlackBorders, resolve_preprocess_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Profile dataset geometry and preprocessing pressure (crop activation + local padding) "
            "without touching src/."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/000-template/config.yaml",
        help="Pipeline config used to resolve preprocessing modes and local resize edge.",
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=None,
        help="Override data root. Defaults to config.data.root_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/debug/preprocess-geometry",
        help="Where to write CSV/HTML reports.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional dataset filter, e.g. LynxID2025 SalamanderID2025",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["all", "train", "test"],
        help="Subset of metadata rows to profile.",
    )
    parser.add_argument(
        "--max-images-per-group",
        type=int,
        default=200,
        help="Per (dataset, split) cap. 0 means all rows.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle each group before truncating with --max-images-per-group.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    parser.add_argument(
        "--black-threshold",
        type=int,
        default=None,
        help="Override crop-black threshold (defaults to config).",
    )
    parser.add_argument(
        "--black-padding",
        type=int,
        default=None,
        help="Override crop-black padding (defaults to config).",
    )
    parser.add_argument(
        "--local-long-edge",
        type=int,
        default=None,
        help="Override local resize long edge (defaults to config.local.local_resize_long_edge).",
    )
    parser.add_argument(
        "--topk-outliers",
        type=int,
        default=10,
        help="How many rows to show in the HTML outlier sections.",
    )
    return parser.parse_args()


def _compute_crop_box(
    arr: np.ndarray,
    threshold: int,
    padding: int,
) -> tuple[int, int, int, int, bool]:
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if arr.ndim == 2:
        mask = arr > threshold
    else:
        mask = np.any(arr > threshold, axis=-1)

    if not np.any(mask):
        return 0, 0, w - 1, h - 1, False

    ys, xs = np.where(mask)
    x0 = max(0, int(xs.min()) - padding)
    x1 = min(w - 1, int(xs.max()) + padding)
    y0 = max(0, int(ys.min()) - padding)
    y1 = min(h - 1, int(ys.max()) + padding)
    changed = not (x0 == 0 and y0 == 0 and x1 == w - 1 and y1 == h - 1)
    return x0, y0, x1, y1, changed


def _resize_with_long_edge(w: int, h: int, long_edge: int) -> tuple[int, int]:
    if long_edge <= 0:
        raise ValueError(f"local long edge must be > 0, got {long_edge}")
    scale = float(long_edge) / float(max(1, max(w, h)))
    new_w = max(1, int(round(float(w) * scale)))
    new_h = max(1, int(round(float(h) * scale)))
    return new_w, new_h


def _sample_groups(
    df: pd.DataFrame,
    max_images_per_group: int,
    shuffle: bool,
    seed: int,
) -> pd.DataFrame:
    if max_images_per_group <= 0:
        return df.reset_index(drop=True)

    rng = np.random.default_rng(int(seed))
    parts: list[pd.DataFrame] = []
    for _, group in df.groupby(["dataset", "split"], sort=True):
        g = group.copy()
        if shuffle:
            g = g.sample(frac=1.0, random_state=int(rng.integers(1_000_000_000)))
        if len(g) > max_images_per_group:
            g = g.head(max_images_per_group)
        parts.append(g)
    return pd.concat(parts, axis=0).reset_index(drop=True)


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    def q10(x: pd.Series) -> float:
        return float(np.quantile(x.astype(float), 0.10))

    def q90(x: pd.Series) -> float:
        return float(np.quantile(x.astype(float), 0.90))

    summary = (
        df.groupby(["dataset", "split", "preprocess_mode"], as_index=False)
        .agg(
            n=("image_id", "count"),
            width_mean=("width", "mean"),
            height_mean=("height", "mean"),
            aspect_mean=("aspect_ratio", "mean"),
            aspect_std=("aspect_ratio", "std"),
            crop_candidate_changed_rate=("crop_candidate_changed", "mean"),
            crop_candidate_area_ratio_mean=("crop_candidate_area_ratio", "mean"),
            preprocessed_area_ratio_mean=("preprocessed_area_ratio", "mean"),
            local_pad_frac_mean=("local_pad_fraction", "mean"),
            local_pad_frac_q10=("local_pad_fraction", q10),
            local_pad_frac_q90=("local_pad_fraction", q90),
            local_pad_frac_max=("local_pad_fraction", "max"),
            kornia_scale_mean=("kornia_scale", "mean"),
        )
        .sort_values(["dataset", "split"])
        .reset_index(drop=True)
    )
    return summary


def _write_html_report(
    out_dir: Path,
    summary_df: pd.DataFrame,
    image_df: pd.DataFrame,
    cfg_path: str,
    root_dir: str,
    topk_outliers: int,
) -> Path:
    html_path = out_dir / "index.html"
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Preprocess Geometry Profile</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 20px; }",
        "table { border-collapse: collapse; width: 100%; margin-bottom: 24px; }",
        "th, td { border: 1px solid #ddd; padding: 8px; vertical-align: top; }",
        "th { background: #f7f7f7; }",
        "h2 { margin-top: 28px; }",
        ".mono { font-family: monospace; }",
        "</style></head><body>",
        "<h1>Preprocess Geometry Profile</h1>",
        f"<p>config: <span class='mono'>{cfg_path}</span><br>root: <span class='mono'>{root_dir}</span></p>",
        "<h2>Group Summary</h2>",
        summary_df.to_html(index=False, border=0, classes="summary"),
    ]

    by_dataset = image_df.sort_values("local_pad_fraction", ascending=False).groupby("dataset", sort=True)
    for dataset, block in by_dataset:
        top_k = max(1, int(topk_outliers))
        top_pad = block.head(top_k).copy()
        top_crop = block.sort_values("crop_candidate_area_ratio", ascending=True).head(top_k).copy()
        lines.append(f"<h2>Outliers: {dataset}</h2>")
        lines.append("<h3>Highest local padding fraction</h3>")
        lines.append(top_pad.to_html(index=False, border=0))
        lines.append("<h3>Lowest crop candidate area ratio</h3>")
        lines.append(top_crop.to_html(index=False, border=0))

    lines.extend(["</body></html>"])
    html_path.write_text("\n".join(lines), encoding="utf-8")
    return html_path


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    root_dir = Path(args.root_dir).expanduser() if args.root_dir else Path(cfg.data.root_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    meta_path = root_dir / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found: {meta_path}")

    df = pd.read_csv(meta_path)
    if args.datasets:
        keep = set(args.datasets)
        df = df[df["dataset"].isin(keep)].copy()
    if args.split != "all":
        df = df[df["split"] == args.split].copy()
    if df.empty:
        raise RuntimeError("No rows after dataset/split filtering.")

    df = _sample_groups(
        df=df,
        max_images_per_group=int(args.max_images_per_group),
        shuffle=bool(args.shuffle),
        seed=int(args.seed),
    )

    black_threshold = int(cfg.preprocessing.black_threshold if args.black_threshold is None else args.black_threshold)
    black_padding = int(cfg.preprocessing.black_padding if args.black_padding is None else args.black_padding)
    local_long_edge = int(
        cfg.local.local_resize_long_edge if args.local_long_edge is None else args.local_long_edge
    )
    cropper = CropBlackBorders(threshold=black_threshold, padding=black_padding)

    rows: list[dict[str, object]] = []
    missing_count = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="geometry-profile"):
        dataset = str(row["dataset"])
        split = str(row["split"])
        image_id = int(row["image_id"])
        rel_path = Path(str(row["path"]))
        abs_path = root_dir / rel_path
        if not abs_path.exists():
            missing_count += 1
            continue

        with Image.open(abs_path) as img_in:
            raw = img_in.convert("RGB")
            arr = np.asarray(raw)

        w, h = raw.size
        x0, y0, x1, y1, crop_changed = _compute_crop_box(
            arr,
            threshold=black_threshold,
            padding=black_padding,
        )
        crop_w = int(x1 - x0 + 1)
        crop_h = int(y1 - y0 + 1)
        crop_area_ratio = float(crop_w * crop_h) / float(max(1, w * h))

        preprocess_mode = resolve_preprocess_mode(cfg.preprocessing, dataset)
        pre = cropper(raw) if preprocess_mode == "crop_black" else raw
        pre_w, pre_h = pre.size
        pre_area_ratio = float(pre_w * pre_h) / float(max(1, w * h))

        local_w, local_h = _resize_with_long_edge(pre_w, pre_h, local_long_edge)
        local_pad_fraction = float((local_long_edge * local_long_edge - local_w * local_h)) / float(
            max(1, local_long_edge * local_long_edge)
        )

        kornia_w, kornia_h = (
            _resize_with_long_edge(pre_w, pre_h, local_long_edge) if max(pre_w, pre_h) > local_long_edge else (pre_w, pre_h)
        )
        kornia_scale = float(max(kornia_w, kornia_h)) / float(max(1, max(pre_w, pre_h)))

        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "image_id": image_id,
                "path": rel_path.as_posix(),
                "preprocess_mode": preprocess_mode,
                "width": int(w),
                "height": int(h),
                "aspect_ratio": float(w) / float(max(1, h)),
                "crop_candidate_changed": bool(crop_changed),
                "crop_candidate_area_ratio": float(crop_area_ratio),
                "preprocessed_width": int(pre_w),
                "preprocessed_height": int(pre_h),
                "preprocessed_area_ratio": float(pre_area_ratio),
                "local_resize_width": int(local_w),
                "local_resize_height": int(local_h),
                "local_pad_fraction": float(local_pad_fraction),
                "kornia_width": int(kornia_w),
                "kornia_height": int(kornia_h),
                "kornia_scale": float(kornia_scale),
            }
        )

    if not rows:
        raise RuntimeError("No profile rows created. Check root path and filters.")

    image_df = pd.DataFrame(rows).sort_values(["dataset", "split", "image_id"]).reset_index(drop=True)
    summary_df = _summarize(image_df)

    image_csv = output_dir / "image_metrics.csv"
    summary_csv = output_dir / "group_summary.csv"
    image_df.to_csv(image_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    run_info = {
        "config": str(Path(args.config)),
        "root_dir": str(root_dir),
        "output_dir": str(output_dir),
        "datasets": sorted(image_df["dataset"].unique().tolist()),
        "split": str(args.split),
        "n_rows": int(len(image_df)),
        "missing_images_skipped": int(missing_count),
        "black_threshold": int(black_threshold),
        "black_padding": int(black_padding),
        "local_long_edge": int(local_long_edge),
        "max_images_per_group": int(args.max_images_per_group),
        "shuffle": bool(args.shuffle),
        "seed": int(args.seed),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    html_path = _write_html_report(
        out_dir=output_dir,
        summary_df=summary_df,
        image_df=image_df,
        cfg_path=str(args.config),
        root_dir=str(root_dir),
        topk_outliers=int(args.topk_outliers),
    )

    print(f"Rows profiled: {len(image_df)}")
    print(f"Missing images skipped: {missing_count}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Image metrics CSV: {image_csv}")
    print(f"Manifest: {manifest_path}")
    print(f"HTML report: {html_path}")


if __name__ == "__main__":
    main()
