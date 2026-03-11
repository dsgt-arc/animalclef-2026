#!/usr/bin/env python3
from __future__ import annotations

"""
Run example:
 python scripts/inspect_pipeline_transforms.py \
  --config experiments/000-template/config.yaml \
  --root-dir ~/scratch/animalclef2026 \
  --output-dir artifacts/debug/pipeline-transform-views \
  --split test \
  --max-images-per-dataset 80 \
  --shuffle \
  --seed 42
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
import torchvision.transforms as T
from tqdm import tqdm

from animalclef_pipeline.config import PipelineConfig, load_config
from animalclef_pipeline.match.wildlife_backend import _resize_and_pad_square_keep_aspect
from animalclef_pipeline.preprocess import build_dataset_pre_transform, resolve_preprocess_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create visual galleries of what images look like after each preprocessing/transform branch."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/000-template/config.yaml",
        help="Pipeline config used for preprocessing and transform parameters.",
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
        default="artifacts/debug/pipeline-transform-views",
        help="Output directory for previews + HTML reports.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional dataset filter, e.g. SalamanderID2025 LynxID2025",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["all", "train", "test"],
        help="Metadata split to inspect.",
    )
    parser.add_argument(
        "--max-images-per-dataset",
        type=int,
        default=60,
        help="Cap per dataset. 0 means all rows in the selected split.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle each dataset before truncating.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    parser.add_argument(
        "--preview-long-edge",
        type=int,
        default=320,
        help="Long edge for each column tile in the panel.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=90,
        help="JPEG quality for saved preview panels.",
    )
    return parser.parse_args()


def _resize_for_preview(img: Image.Image, long_edge: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= long_edge:
        return img
    scale = float(long_edge) / float(max(1, max(w, h)))
    new_w = max(1, int(round(float(w) * scale)))
    new_h = max(1, int(round(float(h) * scale)))
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def _sample_per_dataset(
    df: pd.DataFrame,
    max_images_per_dataset: int,
    shuffle: bool,
    seed: int,
) -> pd.DataFrame:
    if max_images_per_dataset <= 0:
        return df.reset_index(drop=True)

    rng = np.random.default_rng(int(seed))
    parts: list[pd.DataFrame] = []
    for _, block in df.groupby("dataset", sort=True):
        g = block.copy()
        if shuffle:
            g = g.sample(frac=1.0, random_state=int(rng.integers(1_000_000_000)))
        if len(g) > max_images_per_dataset:
            g = g.head(max_images_per_dataset)
        parts.append(g)
    return pd.concat(parts, axis=0).reset_index(drop=True)


def _to_pil_from_tensor(tensor: torch.Tensor) -> Image.Image:
    if tensor.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(tensor.shape)}")
    t = tensor.detach().cpu().float().clamp(0.0, 1.0)
    c = int(t.shape[0])
    if c == 1:
        t = t.repeat(3, 1, 1)
    elif c >= 3:
        t = t[:3]
    else:
        t = t.repeat(3 // c + 1, 1, 1)[:3]
    return T.ToPILImage()(t)


def _denormalize(tensor: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    m = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    s = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    return tensor * s + m


def _global_transform_from_cfg(cfg: PipelineConfig) -> tuple[str, T.Compose, tuple[float, ...], tuple[float, ...], int]:
    model_key = str(cfg.global_model.primary_model).strip().lower()
    if model_key in {"megadescriptor", "megadescriptor-l-384", "mega"}:
        size = int(cfg.global_model.mega_image_size)
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
        name = "global_primary:megadescriptor"
    else:
        size = int(cfg.global_model.miew_image_size)
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        name = "global_primary:miewid-msv3"

    transform = T.Compose(
        [
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )
    return name, transform, mean, std, size


def _resize_kornia_if_needed(img_tensor: torch.Tensor, long_edge: int) -> torch.Tensor:
    _, h, w = img_tensor.shape
    if max(h, w) <= long_edge:
        return img_tensor
    scale = float(long_edge) / float(max(h, w))
    new_h = max(1, int(float(h) * scale))
    new_w = max(1, int(float(w) * scale))
    return T.Resize((new_h, new_w))(img_tensor)


def _resize_with_long_edge(w: int, h: int, long_edge: int) -> tuple[int, int]:
    scale = float(long_edge) / float(max(1, max(w, h)))
    new_w = max(1, int(round(float(w) * scale)))
    new_h = max(1, int(round(float(h) * scale)))
    return new_w, new_h


def _build_tile(img: Image.Image, label: str, long_edge: int) -> Image.Image:
    view = _resize_for_preview(img, long_edge=long_edge)
    pad = 8
    label_h = 24
    out = Image.new("RGB", (view.width + pad * 2, view.height + label_h + pad * 2), (250, 250, 250))
    out.paste(view, (pad, label_h + pad))
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, out.width - 1, label_h + pad - 1], fill=(235, 235, 235))
    draw.text((8, 6), label, fill=(40, 40, 40))
    draw.rectangle([0, 0, out.width - 1, out.height - 1], outline=(210, 210, 210))
    return out


def _build_panel(columns: list[tuple[str, Image.Image]], preview_long_edge: int) -> Image.Image:
    tiles = [_build_tile(img=im, label=label, long_edge=preview_long_edge) for label, im in columns]
    gap = 12
    total_w = sum(tile.width for tile in tiles) + gap * max(0, len(tiles) - 1)
    total_h = max(tile.height for tile in tiles)
    canvas = Image.new("RGB", (total_w, total_h), (245, 245, 245))
    x = 0
    for tile in tiles:
        canvas.paste(tile, (x, 0))
        x += tile.width + gap
    return canvas


def _safe_preprocess_to_pil(img: Image.Image, pre_transform) -> Image.Image:
    if pre_transform is None:
        return img
    out = pre_transform(img)
    if isinstance(out, Image.Image):
        return out.convert("RGB")
    if isinstance(out, torch.Tensor):
        return _to_pil_from_tensor(out)
    if isinstance(out, np.ndarray):
        if out.ndim == 2:
            out = np.stack([out] * 3, axis=-1)
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        return Image.fromarray(out).convert("RGB")
    raise TypeError(f"Unsupported pre_transform output type: {type(out)}")


def _dataset_page(
    dataset_dir: Path,
    dataset_name: str,
    rows: list[dict[str, object]],
) -> Path:
    html_path = dataset_dir / "index.html"
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Pipeline Transform Views</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 20px; }",
        "table { border-collapse: collapse; width: 100%; }",
        "th, td { border: 1px solid #ddd; padding: 8px; vertical-align: top; }",
        "th { background: #f7f7f7; position: sticky; top: 0; }",
        "img { max-width: 100%; height: auto; }",
        ".mono { font-family: monospace; }",
        "</style></head><body>",
        f"<h1>Pipeline Transform Views: {dataset_name}</h1>",
        "<table>",
        "<tr><th>image_id</th><th>split</th><th>pre_mode</th><th>raw_size</th><th>pre_size</th>"
        "<th>global_size</th><th>wildlife_size</th><th>wildlife_pad_frac</th><th>kornia_size</th><th>panel</th></tr>",
    ]
    for row in rows:
        preview_rel = Path("previews") / str(row["preview_file"])
        lines.extend(
            [
                "<tr>",
                f"<td class='mono'>{row['image_id']}</td>",
                f"<td>{row['split']}</td>",
                f"<td>{row['preprocess_mode']}</td>",
                f"<td class='mono'>{row['raw_w']}x{row['raw_h']}</td>",
                f"<td class='mono'>{row['pre_w']}x{row['pre_h']}</td>",
                f"<td class='mono'>{row['global_w']}x{row['global_h']}</td>",
                f"<td class='mono'>{row['wildlife_w']}x{row['wildlife_h']}</td>",
                f"<td>{float(row['wildlife_pad_fraction']):.4f}</td>",
                f"<td class='mono'>{row['kornia_w']}x{row['kornia_h']}</td>",
                f"<td><img src='{preview_rel.as_posix()}' alt='panel {row['image_id']}'></td>",
                "</tr>",
            ]
        )
    lines.extend(["</table>", "</body></html>"])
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
    elif cfg.data.datasets:
        keep_cfg = set(cfg.data.datasets)
        df = df[df["dataset"].isin(keep_cfg)].copy()

    if args.split != "all":
        df = df[df["split"] == args.split].copy()

    if df.empty:
        raise RuntimeError("No rows after filtering by dataset/split.")

    df = _sample_per_dataset(
        df=df,
        max_images_per_dataset=int(args.max_images_per_dataset),
        shuffle=bool(args.shuffle),
        seed=int(args.seed),
    )

    global_name, global_transform, global_mean, global_std, global_size = _global_transform_from_cfg(cfg)
    local_long_edge = int(cfg.local.local_resize_long_edge)
    wildlife_transform = T.Compose(
        [
            T.Lambda(partial(_resize_and_pad_square_keep_aspect, long_edge=local_long_edge)),
            T.ToTensor(),
        ]
    )
    to_tensor = T.ToTensor()

    dataset_pages: list[dict[str, object]] = []
    total_rows = 0
    missing_images = 0

    for dataset_name, block in df.groupby("dataset", sort=True):
        dataset_dir = output_dir / str(dataset_name)
        preview_dir = dataset_dir / "previews"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        preview_dir.mkdir(parents=True, exist_ok=True)

        pre_transform = build_dataset_pre_transform(cfg.preprocessing, str(dataset_name))
        preprocess_mode = resolve_preprocess_mode(cfg.preprocessing, str(dataset_name))
        rows: list[dict[str, object]] = []

        for idx, row in tqdm(
            block.reset_index(drop=True).iterrows(),
            total=len(block),
            desc=f"pipeline-views:{dataset_name}",
        ):
            rel_path = Path(str(row["path"]))
            abs_path = root_dir / rel_path
            if not abs_path.exists():
                missing_images += 1
                continue

            with Image.open(abs_path) as img_in:
                raw = img_in.convert("RGB")
            pre = _safe_preprocess_to_pil(raw, pre_transform=pre_transform)

            global_tensor = global_transform(pre)
            global_vis = _to_pil_from_tensor(_denormalize(global_tensor, mean=global_mean, std=global_std))

            wildlife_tensor = wildlife_transform(pre)
            wildlife_vis = _to_pil_from_tensor(wildlife_tensor)

            kornia_tensor = _resize_kornia_if_needed(to_tensor(pre), long_edge=local_long_edge)
            kornia_vis = _to_pil_from_tensor(kornia_tensor)

            raw_w, raw_h = raw.size
            pre_w, pre_h = pre.size
            global_h, global_w = int(global_tensor.shape[1]), int(global_tensor.shape[2])
            wildlife_h, wildlife_w = int(wildlife_tensor.shape[1]), int(wildlife_tensor.shape[2])
            kornia_h, kornia_w = int(kornia_tensor.shape[1]), int(kornia_tensor.shape[2])

            local_resize_w, local_resize_h = _resize_with_long_edge(pre_w, pre_h, local_long_edge)
            wildlife_pad_fraction = float((local_long_edge * local_long_edge - local_resize_w * local_resize_h)) / float(
                max(1, local_long_edge * local_long_edge)
            )

            panel = _build_panel(
                columns=[
                    (f"raw ({raw_w}x{raw_h})", raw),
                    (f"pre ({pre_w}x{pre_h})", pre),
                    (f"{global_name} ({global_size}x{global_size})", global_vis),
                    (f"wildlife local ({wildlife_w}x{wildlife_h})", wildlife_vis),
                    (f"kornia input ({kornia_w}x{kornia_h})", kornia_vis),
                ],
                preview_long_edge=int(args.preview_long_edge),
            )

            image_id = int(row["image_id"])
            preview_name = f"{idx:05d}_{image_id}.jpg"
            panel.save(preview_dir / preview_name, format="JPEG", quality=int(args.jpeg_quality))

            rows.append(
                {
                    "dataset": str(dataset_name),
                    "split": str(row["split"]),
                    "image_id": image_id,
                    "path": rel_path.as_posix(),
                    "preprocess_mode": preprocess_mode,
                    "raw_w": int(raw_w),
                    "raw_h": int(raw_h),
                    "pre_w": int(pre_w),
                    "pre_h": int(pre_h),
                    "global_w": int(global_w),
                    "global_h": int(global_h),
                    "wildlife_w": int(wildlife_w),
                    "wildlife_h": int(wildlife_h),
                    "wildlife_pad_fraction": float(wildlife_pad_fraction),
                    "kornia_w": int(kornia_w),
                    "kornia_h": int(kornia_h),
                    "preview_file": preview_name,
                }
            )

        if not rows:
            continue

        dataset_df = pd.DataFrame(rows).sort_values(["split", "image_id"]).reset_index(drop=True)
        dataset_csv = dataset_dir / "summary.csv"
        dataset_df.to_csv(dataset_csv, index=False)
        html_path = _dataset_page(dataset_dir=dataset_dir, dataset_name=str(dataset_name), rows=dataset_df.to_dict("records"))
        total_rows += len(dataset_df)

        dataset_pages.append(
            {
                "dataset": str(dataset_name),
                "n_rows": int(len(dataset_df)),
                "preprocess_mode": preprocess_mode,
                "summary_csv": dataset_csv.relative_to(output_dir).as_posix(),
                "html": html_path.relative_to(output_dir).as_posix(),
            }
        )

    if not dataset_pages:
        raise RuntimeError("No dataset pages were generated. Check filters and paths.")

    index_lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Pipeline Transform Views Index</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 20px; }",
        "table { border-collapse: collapse; width: 100%; }",
        "th, td { border: 1px solid #ddd; padding: 8px; }",
        "th { background: #f7f7f7; }",
        ".mono { font-family: monospace; }",
        "</style></head><body>",
        "<h1>Pipeline Transform Views Index</h1>",
        f"<p>config: <span class='mono'>{args.config}</span><br>root: <span class='mono'>{root_dir}</span></p>",
        "<table>",
        "<tr><th>dataset</th><th>rows</th><th>pre_mode</th><th>summary.csv</th><th>gallery</th></tr>",
    ]
    for item in dataset_pages:
        index_lines.extend(
            [
                "<tr>",
                f"<td>{item['dataset']}</td>",
                f"<td>{item['n_rows']}</td>",
                f"<td>{item['preprocess_mode']}</td>",
                f"<td class='mono'>{item['summary_csv']}</td>",
                f"<td><a href='{item['html']}'>open</a></td>",
                "</tr>",
            ]
        )
    index_lines.extend(["</table>", "</body></html>"])
    index_path = output_dir / "index.html"
    index_path.write_text("\n".join(index_lines), encoding="utf-8")

    manifest = {
        "config": str(args.config),
        "root_dir": str(root_dir),
        "split": str(args.split),
        "datasets_requested": args.datasets if args.datasets else [],
        "max_images_per_dataset": int(args.max_images_per_dataset),
        "shuffle": bool(args.shuffle),
        "seed": int(args.seed),
        "preview_long_edge": int(args.preview_long_edge),
        "jpeg_quality": int(args.jpeg_quality),
        "global_transform": global_name,
        "global_size": int(global_size),
        "local_long_edge": int(local_long_edge),
        "n_rows_total": int(total_rows),
        "missing_images_skipped": int(missing_images),
        "dataset_pages": dataset_pages,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Datasets generated: {len(dataset_pages)}")
    print(f"Rows visualized: {total_rows}")
    print(f"Missing images skipped: {missing_images}")
    print(f"Index HTML: {index_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
