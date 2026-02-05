from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from wildfusion_baseline.dataset_registry import resolve_dataset_class, dataset_slug
from wildfusion_baseline.image_dataset import (
    default_sam3_prompts,
    resolve_mask_cache_dir,
    should_use_bbox,
    validate_bbox_coverage,
)


@dataclass
class OverlayItem:
    rel_path: str
    img_path: Path
    mask_path: Path
    bbox: Iterable[float] | None


DEFAULT_OVERLAY_SAMPLES = 9
GRID_COLUMNS = 3
GRID_PADDING = 8
GRID_BG_COLOR = (0, 0, 0)


def _load_metadata(data_root: str, dataset: str):
    data_dir = Path(data_root).expanduser() / dataset_slug(dataset)
    data_dir.mkdir(parents=True, exist_ok=True)
    marker = data_dir / "already_downloaded"

    dataset_cls = resolve_dataset_class(dataset)
    if not marker.exists():
        dataset_cls.get_data(root=str(data_dir))
        marker.write_text("ok\n")

    return dataset_cls(root=str(data_dir))


def _resolve_prompt_key(dataset: str, mask_prompt: str | None) -> str:
    prompt_value = (mask_prompt or "").strip()
    if not prompt_value or prompt_value.lower() == "auto":
        prompts = default_sam3_prompts(dataset)
        if not prompts:
            raise ValueError("mask_prompt is required for this dataset")
        return "auto"

    prompts = [p.strip() for p in prompt_value.split(",") if p.strip()]
    if not prompts:
        raise ValueError("mask_prompt must contain at least one prompt")
    return ",".join(prompts)


def _bbox_bounds(img: Image.Image, bbox: Iterable[float]) -> tuple[int, int, int, int]:
    x, y, w, h = (float(v) for v in bbox)
    left = max(0, int(math.floor(x)))
    top = max(0, int(math.floor(y)))
    right = min(img.width, int(math.ceil(x + w)))
    bottom = min(img.height, int(math.ceil(y + h)))
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid bbox crop region: {bbox}")
    return left, top, right, bottom


def _crop_image(img: Image.Image, bbox: Iterable[float]) -> Image.Image:
    left, top, right, bottom = _bbox_bounds(img, bbox)
    return img.crop((left, top, right, bottom))


def _parse_color(value: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError("color must be R,G,B")
    rgb = tuple(int(p) for p in parts)
    if any(c < 0 or c > 255 for c in rgb):
        raise ValueError("color values must be between 0 and 255")
    return rgb  # type: ignore[return-value]


def _build_items(metadata, mask_cache_dir: Path, use_bbox: bool) -> list[OverlayItem]:
    df = metadata.df.reset_index(drop=True)
    col_path = getattr(metadata, "col_path", "path")
    root = getattr(metadata, "root", None)

    items: list[OverlayItem] = []
    for _, row in df.iterrows():
        rel_path = str(row[col_path])
        img_path = Path(root) / rel_path if root else Path(rel_path)
        mask_rel = Path(rel_path).with_suffix(".png")
        mask_path = mask_cache_dir / mask_rel
        if not mask_path.is_file():
            continue
        bbox = row["bbox"] if use_bbox else None
        items.append(OverlayItem(rel_path=rel_path, img_path=img_path, mask_path=mask_path, bbox=bbox))
    return items


def _load_image(path: Path) -> Image.Image:
    with Image.open(path) as img_file:
        return img_file.convert("RGB")


def _load_mask(path: Path) -> Image.Image:
    with Image.open(path) as mask_file:
        return mask_file.convert("L")


def _apply_overlay(img: Image.Image, mask: np.ndarray, alpha: float, color: tuple[int, int, int]) -> Image.Image:
    base = np.array(img, dtype=np.float32)
    overlay = base.copy()
    color_arr = np.array(color, dtype=np.float32)
    overlay[mask] = (1.0 - alpha) * base[mask] + alpha * color_arr
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")


def _render_bbox_overlay(
    item: OverlayItem,
    alpha: float,
    color: tuple[int, int, int],
    bbox_enabled: bool,
) -> Image.Image:
    img = _load_image(item.img_path)
    if bbox_enabled and item.bbox is not None:
        img = _crop_image(img, item.bbox)

    mask_img = _load_mask(item.mask_path)
    if mask_img.size != img.size:
        raise ValueError(
            f"Mask size mismatch for {item.rel_path}: mask {mask_img.size} vs image {img.size}"
        )

    mask = np.array(mask_img) > 0
    return _apply_overlay(img, mask, alpha, color)


def _render_full_overlay(
    item: OverlayItem,
    alpha: float,
    color: tuple[int, int, int],
    bbox_enabled: bool,
) -> Image.Image:
    img = _load_image(item.img_path)
    mask_img = _load_mask(item.mask_path)
    mask = np.array(mask_img) > 0

    if bbox_enabled and item.bbox is not None:
        left, top, right, bottom = _bbox_bounds(img, item.bbox)
        expected_size = (right - left, bottom - top)
        if mask_img.size != expected_size:
            raise ValueError(
                f"Mask size mismatch for {item.rel_path}: mask {mask_img.size} vs expected {expected_size}"
            )
        full_mask = np.zeros((img.height, img.width), dtype=bool)
        full_mask[top:bottom, left:right] = mask
    else:
        if mask_img.size != img.size:
            raise ValueError(
                f"Mask size mismatch for {item.rel_path}: mask {mask_img.size} vs image {img.size}"
            )
        full_mask = mask

    return _apply_overlay(img, full_mask, alpha, color)


def _make_grid(images: list[Image.Image], columns: int = GRID_COLUMNS) -> Image.Image:
    if not images:
        raise ValueError("No overlays generated")
    max_w = max(img.width for img in images)
    max_h = max(img.height for img in images)
    rows = math.ceil(len(images) / columns)
    grid_w = columns * max_w + GRID_PADDING * (columns - 1)
    grid_h = rows * max_h + GRID_PADDING * (rows - 1)
    canvas = Image.new("RGB", (grid_w, grid_h), color=GRID_BG_COLOR)
    for idx, img in enumerate(images):
        row = idx // columns
        col = idx % columns
        x = col * (max_w + GRID_PADDING) + (max_w - img.width) // 2
        y = row * (max_h + GRID_PADDING) + (max_h - img.height) // 2
        canvas.paste(img, (x, y))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Render SAM3 mask overlays to artifacts.")
    parser.add_argument("--data-root", default="~/scratch/animalclef")
    parser.add_argument("--dataset", default="whaleshark")
    parser.add_argument("--mask-prompt", default="auto")
    parser.add_argument("--mask-cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducible sampling")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--color", default="0,255,0")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    if not (0.0 < args.alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")

    dataset = args.dataset
    metadata = _load_metadata(args.data_root, dataset)
    df = metadata.df

    bbox_enabled = should_use_bbox(dataset, True)
    if not bbox_enabled:
        print("dataset has no bbox support; bbox overlays will match full image")
    if bbox_enabled:
        validate_bbox_coverage(df, dataset)

    prompt_key = _resolve_prompt_key(dataset, args.mask_prompt)
    mask_cache_dir = resolve_mask_cache_dir(
        args.data_root,
        dataset,
        prompt_key,
        args.mask_cache_dir,
        use_bbox=bbox_enabled,
    )

    items = _build_items(metadata, mask_cache_dir, bbox_enabled)
    if not items:
        raise ValueError(f"No masks found under {mask_cache_dir}")

    rng = random.Random(args.seed) if args.seed is not None else random.SystemRandom()
    num_samples = min(DEFAULT_OVERLAY_SAMPLES, len(items))
    if num_samples < len(items):
        items = rng.sample(items, num_samples)

    script_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else script_dir / "artifacts" / "overlays"
    output_dir.mkdir(parents=True, exist_ok=True)
    color = _parse_color(args.color)

    bbox_overlays: list[Image.Image] = []
    full_overlays: list[Image.Image] = []
    for item in items:
        try:
            bbox_overlay = _render_bbox_overlay(item, args.alpha, color, bbox_enabled)
            full_overlay = _render_full_overlay(item, args.alpha, color, bbox_enabled)
        except Exception as exc:
            print(f"skipped {item.rel_path}: {exc}")
            continue
        bbox_overlays.append(bbox_overlay)
        full_overlays.append(full_overlay)

    bbox_grid = _make_grid(bbox_overlays)
    full_grid = _make_grid(full_overlays)

    bbox_path = output_dir / "overlays_bbox.png"
    full_path = output_dir / "overlays_full.png"
    bbox_grid.save(bbox_path)
    full_grid.save(full_path)

    print(f"Saved {len(bbox_overlays)} overlays to {bbox_path}")
    print(f"Saved {len(full_overlays)} overlays to {full_path}")


if __name__ == "__main__":
    main()
