#!/usr/bin/env python3
from __future__ import annotations

"""
Run example:
PYTHONPATH=src python scripts/inspect_lynx_crop_black.py \
  --root-dir ~/scratch/animalclef2026 \
  --output-dir artifacts/debug/lynx-crop-black \
  --split all \
  --max-images 300 \
  --shuffle \
  --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

from animalclef_pipeline.preprocess import CropBlackBorders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visual QA tool for Lynx black-border cropping."
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default="~/scratch/animalclef2026",
        help="Competition dataset root containing metadata.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/debug/lynx-crop-black",
        help="Directory for generated previews and reports",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["all", "train", "test"],
        help="Subset of Lynx images to inspect",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Maximum number of images to process (0 means all)",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle rows before truncating via --max-images",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=8,
        help="Pixel threshold used by crop_black transform",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=0,
        help="Padding (pixels) around detected non-black box",
    )
    parser.add_argument(
        "--preview-long-edge",
        type=int,
        default=600,
        help="Long-edge size for preview tiles",
    )
    parser.add_argument(
        "--only-changed",
        action="store_true",
        help="Only write previews where crop changed image bounds",
    )
    return parser.parse_args()


def _compute_crop_box(img: Image.Image, threshold: int, padding: int) -> tuple[int, int, int, int, bool]:
    arr = np.asarray(img)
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


def _resize_for_preview(img: Image.Image, long_edge: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= long_edge:
        return img
    scale = float(long_edge) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def _build_pair_preview(
    before: Image.Image,
    after: Image.Image,
    bbox: tuple[int, int, int, int],
    changed: bool,
    preview_long_edge: int,
) -> Image.Image:
    before_view = before.copy()
    draw = ImageDraw.Draw(before_view)
    color = (220, 30, 30) if changed else (40, 160, 40)
    draw.rectangle(bbox, outline=color, width=3)

    before_view = _resize_for_preview(before_view, preview_long_edge)
    after_view = _resize_for_preview(after, preview_long_edge)

    gap = 12
    out_w = before_view.width + gap + after_view.width
    out_h = max(before_view.height, after_view.height)
    canvas = Image.new("RGB", (out_w, out_h), (250, 250, 250))
    canvas.paste(before_view, (0, 0))
    canvas.paste(after_view, (before_view.width + gap, 0))
    return canvas


def _write_html_report(
    output_dir: Path,
    rows: list[dict[str, object]],
    csv_name: str,
) -> Path:
    html_path = output_dir / "index.html"
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Lynx Crop Debug</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 20px; }",
        "table { border-collapse: collapse; width: 100%; }",
        "th, td { border: 1px solid #ddd; padding: 8px; vertical-align: top; }",
        "th { background: #f5f5f5; position: sticky; top: 0; }",
        "img { max-width: 100%; height: auto; }",
        ".mono { font-family: monospace; }",
        "</style></head><body>",
        "<h1>Lynx Crop Black Debug</h1>",
        f"<p>CSV summary: <span class='mono'>{csv_name}</span></p>",
        "<table>",
        "<tr><th>image_id</th><th>split</th><th>changed</th><th>orig_size</th><th>crop_size</th><th>area_ratio</th><th>preview</th></tr>",
    ]
    for row in rows:
        preview_rel = Path("previews") / str(row["preview_file"])
        lines.extend(
            [
                "<tr>",
                f"<td class='mono'>{row['image_id']}</td>",
                f"<td>{row['split']}</td>",
                f"<td>{row['changed']}</td>",
                f"<td class='mono'>{row['orig_w']}x{row['orig_h']}</td>",
                f"<td class='mono'>{row['crop_w']}x{row['crop_h']}</td>",
                f"<td>{float(row['crop_area_ratio']):.4f}</td>",
                f"<td><img src='{preview_rel.as_posix()}' alt='preview {row['image_id']}'></td>",
                "</tr>",
            ]
        )
    lines.extend(["</table>", "</body></html>"])
    html_path.write_text("\n".join(lines), encoding="utf-8")
    return html_path


def main() -> None:
    args = parse_args()
    root_dir = Path(args.root_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    preview_dir = output_dir / "previews"
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    meta_path = root_dir / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found: {meta_path}")

    df = pd.read_csv(meta_path)
    df = df[df["dataset"] == "LynxID2025"].copy()
    if args.split != "all":
        df = df[df["split"] == args.split].copy()

    if df.empty:
        raise RuntimeError("No Lynx rows found for the requested split.")

    if args.shuffle:
        df = df.sample(frac=1.0, random_state=int(args.seed)).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if int(args.max_images) > 0:
        df = df.head(int(args.max_images)).copy()

    cropper = CropBlackBorders(threshold=int(args.threshold), padding=int(args.padding))

    rows: list[dict[str, object]] = []
    changed_count = 0
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Lynx crop QA"):
        rel_path = Path(str(row["path"]))
        img_path = root_dir / rel_path
        if not img_path.exists():
            continue

        before = Image.open(img_path).convert("RGB")
        x0, y0, x1, y1, changed = _compute_crop_box(
            before, threshold=int(args.threshold), padding=int(args.padding)
        )
        after = cropper(before)

        if changed:
            changed_count += 1
        if args.only_changed and not changed:
            continue

        preview = _build_pair_preview(
            before=before,
            after=after,
            bbox=(x0, y0, x1, y1),
            changed=changed,
            preview_long_edge=int(args.preview_long_edge),
        )

        image_id = str(row["image_id"])
        preview_name = f"{idx:05d}_{image_id}.jpg"
        preview_path = preview_dir / preview_name
        preview.save(preview_path, format="JPEG", quality=90)

        orig_w, orig_h = before.size
        crop_w, crop_h = after.size
        crop_area_ratio = float(crop_w * crop_h) / float(max(1, orig_w * orig_h))

        rows.append(
            {
                "image_id": image_id,
                "split": str(row["split"]),
                "path": rel_path.as_posix(),
                "changed": bool(changed),
                "orig_w": int(orig_w),
                "orig_h": int(orig_h),
                "crop_w": int(crop_w),
                "crop_h": int(crop_h),
                "crop_area_ratio": float(crop_area_ratio),
                "crop_x0": int(x0),
                "crop_y0": int(y0),
                "crop_x1": int(x1),
                "crop_y1": int(y1),
                "preview_file": preview_name,
            }
        )

    if not rows:
        raise RuntimeError("No previews were generated. Check input paths and flags.")

    report_df = pd.DataFrame(rows).sort_values(["split", "image_id"]).reset_index(drop=True)
    csv_path = output_dir / "summary.csv"
    report_df.to_csv(csv_path, index=False)

    html_path = _write_html_report(
        output_dir=output_dir,
        rows=report_df.to_dict(orient="records"),
        csv_name=csv_path.name,
    )

    print(f"Lynx rows scanned: {len(df)}")
    print(f"Rows with changed crop bounds: {changed_count}")
    print(f"Rows exported to report: {len(report_df)}")
    print(f"Summary CSV: {csv_path}")
    print(f"HTML report: {html_path}")


if __name__ == "__main__":
    main()
