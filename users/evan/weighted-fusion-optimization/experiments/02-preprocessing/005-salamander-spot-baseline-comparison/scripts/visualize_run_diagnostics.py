#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CANDIDATE_DIR = THIS_DIR.parent / "artifacts"
DEFAULT_BASELINE_DIR = (
    THIS_DIR.parent.parent.parent / "01-baseline" / "001-baseline-megadescriptor" / "artifacts"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Render lightweight visual QA assets for the current 005 salamander local-mask run "
            "using cached masks and existing cluster outputs."
        )
    )
    p.add_argument("--root-dir", type=str, default="~/scratch/animalclef2026")
    p.add_argument("--candidate-dir", type=str, default=str(DEFAULT_CANDIDATE_DIR))
    p.add_argument("--baseline-dir", type=str, default=str(DEFAULT_BASELINE_DIR))
    p.add_argument("--dataset", type=str, default="SalamanderID2025")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--tile-size", type=int, default=220)
    p.add_argument("--max-images", type=int, default=36)
    return p.parse_args()


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dataset_diag(run_dir: Path, dataset: str) -> dict:
    summary = _load_json(run_dir / "summary.json")
    if dataset not in summary:
        raise KeyError(f"Dataset '{dataset}' not found in {run_dir / 'summary.json'}")
    return summary[dataset]


def _spot_cache_dir(candidate_dir: Path, dataset: str, diag: dict) -> Path:
    ds_dir = candidate_dir / dataset
    cache_subdir = str((((diag.get("local") or {}).get("salamander_spot") or {}).get("cache_subdir")) or "spot_cache")
    cache_root = ds_dir / cache_subdir
    subdirs = sorted([p for p in cache_root.iterdir() if p.is_dir()]) if cache_root.exists() else []
    if len(subdirs) != 1:
        raise RuntimeError(
            f"Expected exactly one spot-cache profile directory under {cache_root}, found {len(subdirs)}"
        )
    return subdirs[0]


def _cluster_sizes(series: pd.Series) -> pd.Series:
    out = pd.Series(np.zeros(len(series), dtype=np.int64), index=series.index)
    valid = series.notna()
    if not bool(valid.any()):
        return out
    counts = series.loc[valid].astype(str).value_counts()
    out.loc[valid] = series.loc[valid].astype(str).map(counts).astype(np.int64)
    return out


def _tile_with_text(image: Image.Image, lines: Iterable[str], tile_size: int) -> Image.Image:
    img = image.convert("RGB").resize((tile_size, tile_size))
    canvas = Image.new("RGB", (tile_size, tile_size + 58), color=(10, 10, 10))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    y = tile_size + 4
    for line in lines:
        draw.text((6, y), str(line), fill=(245, 245, 245), font=font)
        y += 11
    return canvas


def _mask_overlay(rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    base = rgb.astype(np.float32).copy()
    mask = mask_u8 > 0
    if mask.any():
        base[mask, 0] = 0.35 * base[mask, 0] + 0.65 * 255.0
        base[mask, 1] = 0.55 * base[mask, 1]
        base[mask, 2] = 0.55 * base[mask, 2]
    return np.clip(base, 0, 255).astype(np.uint8)


def _compose_grid(rows: list[dict[str, object]], out_path: Path, *, tile_size: int, title: str) -> None:
    if not rows:
        return
    cols = min(6, len(rows))
    cell_h = tile_size + 58
    title_h = 28
    n_rows = int(math.ceil(len(rows) / cols))
    canvas = Image.new("RGB", (cols * tile_size, title_h + n_rows * cell_h), color=(18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(245, 245, 245), font=ImageFont.load_default())

    for idx, row in enumerate(rows):
        with Image.open(Path(row["abs_path"])) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        overlay = Image.fromarray(_mask_overlay(rgb, row["local_mask_clean"]))
        tile = _tile_with_text(
            overlay,
            [
                f"id={row['image_id']}",
                f"cand={row['candidate_cluster_size']} base={row['baseline_cluster_size']}",
                f"mask={row['local_mask_frac']:.3f} c={row['const_norm']:.2f} d={row['delaunay_norm']:.2f}",
                f"{row['split']} {row['orientation']}",
            ],
            tile_size=tile_size,
        )
        x = (idx % cols) * tile_size
        y = title_h + (idx // cols) * cell_h
        canvas.paste(tile, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _load_mask_rows(cache_dir: Path, *, mask_mode: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    mask_key = "body_mask_clean" if str(mask_mode).strip().lower() == "body" else "spot_mask_clean"
    for path in sorted(cache_dir.glob("*.npz")):
        data = np.load(path)
        mask = np.asarray(data[mask_key], dtype=np.uint8)
        const = np.asarray(data["constellation_desc"], dtype=np.float32)
        delaunay = np.asarray(data["delaunay_desc"], dtype=np.float32)
        rows.append(
            {
                "image_id": str(path.stem),
                "local_mask_clean": mask,
                "local_mask_pixels": int(np.count_nonzero(mask)),
                "local_mask_frac": float(np.count_nonzero(mask) / max(1, mask.size)),
                "const_norm": float(np.linalg.norm(const)),
                "delaunay_norm": float(np.linalg.norm(delaunay)),
                "constellation_zero": bool(np.linalg.norm(const) < 1e-8),
                "delaunay_zero": bool(np.linalg.norm(delaunay) < 1e-8),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    root_dir = Path(args.root_dir).expanduser().resolve()
    candidate_dir = Path(args.candidate_dir).expanduser().resolve()
    baseline_dir = Path(args.baseline_dir).expanduser().resolve()
    dataset = str(args.dataset)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else candidate_dir / "visual_diagnostics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_diag = _dataset_diag(candidate_dir, dataset)
    baseline_diag = _dataset_diag(baseline_dir, dataset)
    mask_mode = str((((candidate_diag.get("local") or {}).get("salamander_spot") or {}).get("local_mask_mode")) or "spot")
    spot_cache_dir = _spot_cache_dir(candidate_dir, dataset, candidate_diag)

    meta = pd.read_csv(root_dir / "metadata.csv")
    meta = meta.loc[meta["dataset"].astype(str) == dataset].copy()
    meta["image_id"] = meta["image_id"].astype(str)
    meta["orientation"] = meta["orientation"].fillna("NA").astype(str)
    meta["abs_path"] = meta["path"].astype(str).map(lambda p: str((root_dir / p).resolve()))

    candidate_clusters = pd.read_csv(candidate_dir / dataset / "clusters.csv")
    baseline_clusters = pd.read_csv(baseline_dir / dataset / "clusters.csv")
    candidate_clusters["image_id"] = candidate_clusters["image_id"].astype(str)
    baseline_clusters["image_id"] = baseline_clusters["image_id"].astype(str)
    candidate_clusters = candidate_clusters.rename(columns={"cluster": "candidate_cluster"})
    baseline_clusters = baseline_clusters.rename(columns={"cluster": "baseline_cluster"})

    spot_df = _load_mask_rows(spot_cache_dir, mask_mode=mask_mode)
    merged = (
        spot_df.merge(meta, on="image_id", how="left")
        .merge(candidate_clusters, on="image_id", how="left")
        .merge(baseline_clusters, on="image_id", how="left")
    )
    merged["candidate_cluster_size"] = _cluster_sizes(merged["candidate_cluster"])
    merged["baseline_cluster_size"] = _cluster_sizes(merged["baseline_cluster"])
    merged["in_candidate_largest_cluster"] = (
        merged["candidate_cluster_size"] == int(merged["candidate_cluster_size"].max())
    )
    merged["in_baseline_largest_cluster"] = (
        merged["baseline_cluster_size"] == int(merged["baseline_cluster_size"].max())
    )

    csv_df = merged.drop(columns=["local_mask_clean"]).copy()
    csv_df.to_csv(output_dir / "per_image_local_mask_cluster_diagnostics.csv", index=False)

    max_images = max(1, int(args.max_images))
    tile_size = max(80, int(args.tile_size))

    cand_largest = (
        merged.loc[merged["in_candidate_largest_cluster"]]
        .sort_values(["orientation", "image_id"])
        .head(max_images)
    )
    base_largest = (
        merged.loc[merged["in_baseline_largest_cluster"]]
        .sort_values(["orientation", "image_id"])
        .head(max_images)
    )
    candidate_singletons = (
        merged.loc[merged["candidate_cluster_size"] == 1]
        .sort_values(["local_mask_frac", "image_id"], ascending=[True, True])
        .head(max_images)
    )
    smallest_masks = merged.nsmallest(max_images, "local_mask_frac")
    largest_masks = merged.nlargest(max_images, "local_mask_frac")
    degenerate_geom = (
        merged.loc[merged["constellation_zero"] | merged["delaunay_zero"]]
        .sort_values(["constellation_zero", "delaunay_zero", "image_id"], ascending=[False, False, True])
        .head(max_images)
    )

    _compose_grid(
        cand_largest.to_dict(orient="records"),
        output_dir / "candidate_largest_cluster_grid.png",
        tile_size=tile_size,
        title=(
            f"{dataset}: candidate largest cluster "
            f"(size={int(merged['candidate_cluster_size'].max())}, threshold={candidate_diag['cluster_params']['threshold']})"
        ),
    )
    _compose_grid(
        base_largest.to_dict(orient="records"),
        output_dir / "baseline_largest_cluster_grid.png",
        tile_size=tile_size,
        title=(
            f"{dataset}: baseline largest cluster "
            f"(size={int(merged['baseline_cluster_size'].max())}, threshold={baseline_diag['cluster_params']['threshold']})"
        ),
    )
    _compose_grid(
        candidate_singletons.to_dict(orient="records"),
        output_dir / "candidate_singletons_grid.png",
        tile_size=tile_size,
        title=f"{dataset}: candidate singleton examples",
    )
    _compose_grid(
        smallest_masks.to_dict(orient="records"),
        output_dir / "smallest_local_masks_grid.png",
        tile_size=tile_size,
        title=f"{dataset}: smallest cached {mask_mode}-mask fractions",
    )
    _compose_grid(
        largest_masks.to_dict(orient="records"),
        output_dir / "largest_local_masks_grid.png",
        tile_size=tile_size,
        title=f"{dataset}: largest cached {mask_mode}-mask fractions",
    )
    _compose_grid(
        degenerate_geom.to_dict(orient="records"),
        output_dir / "degenerate_geometry_grid.png",
        tile_size=tile_size,
        title=f"{dataset}: zero-norm geometry descriptor examples",
    )

    summary = {
        "dataset": dataset,
        "candidate_threshold": float(candidate_diag["cluster_params"]["threshold"]),
        "baseline_threshold": float(baseline_diag["cluster_params"]["threshold"]),
        "candidate_n_clusters_test": int(candidate_clusters["candidate_cluster"].astype(str).nunique()),
        "baseline_n_clusters_test": int(baseline_clusters["baseline_cluster"].astype(str).nunique()),
        "candidate_largest_cluster_size": int(merged["candidate_cluster_size"].max()),
        "baseline_largest_cluster_size": int(merged["baseline_cluster_size"].max()),
        "candidate_singletons": int((merged["candidate_cluster_size"] == 1).sum()),
        "baseline_singletons": int((merged["baseline_cluster_size"] == 1).sum()),
        "spot_cache_files": int(len(merged)),
        "constellation_zero_count": int(merged["constellation_zero"].sum()),
        "delaunay_zero_count": int(merged["delaunay_zero"].sum()),
        "local_mask_mode": mask_mode,
        "local_mask_frac_min": float(merged["local_mask_frac"].min()),
        "local_mask_frac_median": float(merged["local_mask_frac"].median()),
        "local_mask_frac_max": float(merged["local_mask_frac"].max()),
        "output_dir": str(output_dir),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
