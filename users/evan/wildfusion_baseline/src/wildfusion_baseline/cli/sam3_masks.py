from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import typer
from PIL import Image
from tqdm import tqdm

from ..dataset_registry import canonical_dataset_name, dataset_slug, resolve_dataset_class
from ..image_dataset import (
    _crop_image,
    default_sam3_prompts,
    resolve_mask_cache_dir,
    should_use_bbox,
    validate_bbox_coverage,
)
from .app import app


@dataclass
class MaskItem:
    rel_path: str
    img_path: Path
    mask_path: Path
    bbox: Iterable[float] | None


def _resolve_device(device: str) -> str:
    if device == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return device


def _load_metadata(data_root: str, dataset: str):
    data_dir = Path(data_root).expanduser() / dataset_slug(dataset)
    data_dir.mkdir(parents=True, exist_ok=True)
    marker = data_dir / "already_downloaded"

    dataset_cls = resolve_dataset_class(dataset)

    if not marker.exists():
        dataset_cls.get_data(root=str(data_dir))
        marker.write_text("ok\n")

    return dataset_cls(root=str(data_dir))


def _resolve_prompts(dataset: str, mask_prompt: str | None) -> tuple[list[str], str]:
    prompt_value = (mask_prompt or "").strip()
    if not prompt_value or prompt_value.lower() == "auto":
        prompts = default_sam3_prompts(dataset)
        if not prompts:
            raise ValueError("mask_prompt is required when mask_source is 'sam3'")
        return prompts, "auto"

    prompts = [p.strip() for p in prompt_value.split(",") if p.strip()]
    if not prompts:
        raise ValueError("mask_prompt must contain at least one prompt")
    return prompts, ",".join(prompts)


def _chunked(items: list[MaskItem], batch_size: int) -> Iterable[list[MaskItem]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _union_instance_masks(result) -> np.ndarray | None:
    masks = result.get("masks") if isinstance(result, dict) else None
    if masks is None:
        return None
    if hasattr(masks, "detach"):
        masks = masks.detach().cpu().numpy()
    elif isinstance(masks, list):
        if not masks:
            return None
        masks = np.stack(masks, axis=0)
    if masks is None or masks.size == 0:
        return None
    if masks.dtype != bool:
        masks = masks > 0
    return np.any(masks, axis=0)


@app.command()
def sam3_masks(
    data_root: str = typer.Option("~/scratch/animalclef", "--data-root", "-d", help="Root directory for data storage"),
    dataset: str = typer.Option(
        "WhaleSharkID",
        "--dataset",
        help=(
            "WildlifeDatasets dataset name/alias (e.g., WhaleSharkID, GiraffeZebraID; "
            "aliases: gzgc, whaleshark)"
        ),
    ),
    use_bbox: bool = typer.Option(
        True,
        "--use-bbox/--no-bbox",
        help="Crop images to COCO bounding boxes before SAM3 (WhaleSharkID/GZGC).",
    ),
    mask_prompt: str | None = typer.Option(
        "auto",
        "--mask-prompt",
        help="Text prompt(s) for SAM3 (auto or comma-separated list).",
    ),
    mask_cache_dir: str | None = typer.Option(
        None,
        "--mask-cache-dir",
        help="Optional SAM3 mask cache root override.",
    ),
    model_id: str = typer.Option("facebook/sam3", "--model-id", help="HuggingFace SAM3 model id"),
    batch_size: int = typer.Option(1, "--batch-size", help="Batch size for SAM3 inference"),
    score_threshold: float = typer.Option(0.5, "--score-threshold", help="Detection score threshold"),
    mask_threshold: float = typer.Option(0.5, "--mask-threshold", help="Mask threshold"),
    device: str = typer.Option("auto", "--device", help="Device: auto, cuda, or cpu"),
    max_images: int | None = typer.Option(None, "--max-images", help="Limit to N images for a smoke run"),
    seed: int = typer.Option(0, "--seed", help="Random seed for max-images sampling"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing masks"),
    empty_policy: str = typer.Option(
        "bbox",
        "--empty-policy",
        help="Action when SAM3 returns no masks (bbox/error).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="List planned work without running SAM3"),
):
    """Precompute SAM3 masks with text prompts (optionally bbox-cropped)."""
    if batch_size < 1:
        typer.secho("batch-size must be >= 1", fg=typer.colors.RED)
        raise typer.Exit(1)
    if not (0.0 <= score_threshold <= 1.0):
        typer.secho("score-threshold must be between 0 and 1", fg=typer.colors.RED)
        raise typer.Exit(1)
    if not (0.0 <= mask_threshold <= 1.0):
        typer.secho("mask-threshold must be between 0 and 1", fg=typer.colors.RED)
        raise typer.Exit(1)
    if empty_policy not in {"bbox", "error"}:
        typer.secho("empty-policy must be 'bbox' or 'error'", fg=typer.colors.RED)
        raise typer.Exit(1)

    device_name = _resolve_device(device)
    if device_name == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                typer.secho("CUDA requested but not available", fg=typer.colors.RED)
                raise typer.Exit(1)
        except ImportError:
            typer.secho("torch is required for SAM3 masks", fg=typer.colors.RED)
            raise typer.Exit(1)

    metadata = _load_metadata(data_root, dataset)
    df = metadata.df

    bbox_enabled = should_use_bbox(dataset, use_bbox)
    if use_bbox and not bbox_enabled:
        typer.secho("use-bbox ignored: dataset has no bbox support", fg=typer.colors.YELLOW)
    if bbox_enabled:
        validate_bbox_coverage(df, canonical_dataset_name(dataset))

    prompts, prompt_key = _resolve_prompts(dataset, mask_prompt)
    mask_cache_root = resolve_mask_cache_dir(
        data_root,
        dataset,
        prompt_key,
        mask_cache_dir,
        use_bbox=bbox_enabled,
    )

    if max_images is not None:
        df = df.sample(n=min(max_images, len(df)), random_state=seed)
    df = df.reset_index(drop=True)

    col_path = getattr(metadata, "col_path", "path")
    root = getattr(metadata, "root", None)

    items: list[MaskItem] = []
    for _, row in df.iterrows():
        rel_path = str(row[col_path])
        img_path = Path(root) / rel_path if root else Path(rel_path)
        mask_rel = Path(rel_path).with_suffix(".png")
        mask_path = Path(mask_cache_root) / mask_rel
        if not overwrite and mask_path.is_file():
            continue
        bbox = row["bbox"] if bbox_enabled else None
        items.append(MaskItem(rel_path=rel_path, img_path=img_path, mask_path=mask_path, bbox=bbox))

    typer.echo("=" * 80)
    typer.echo("SAM3 Mask Precompute")
    typer.echo("=" * 80)
    typer.echo(f"Data Root:            {data_root}")
    typer.echo(f"Dataset:              {dataset}")
    typer.echo(f"Use BBox:             {bbox_enabled}")
    typer.echo(f"Mask Prompt:          {prompt_key} ({', '.join(prompts)})")
    typer.echo(f"Mask Cache Dir:       {mask_cache_root}")
    typer.echo(f"Model ID:             {model_id}")
    typer.echo(f"Batch Size:           {batch_size}")
    typer.echo(f"Score Threshold:      {score_threshold}")
    typer.echo(f"Mask Threshold:       {mask_threshold}")
    typer.echo(f"Device:               {device_name}")
    typer.echo(f"Images to Process:    {len(items)}")
    typer.echo(f"Overwrite:            {overwrite}")
    typer.echo(f"Empty Policy:         {empty_policy}")
    typer.echo("=" * 80)

    if dry_run:
        return
    if not items:
        typer.secho("No masks to generate.", fg=typer.colors.GREEN)
        return

    try:
        import torch
        from transformers import Sam3Model, Sam3Processor
    except ImportError as exc:
        typer.secho(f"Missing dependency for SAM3: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)

    model = Sam3Model.from_pretrained(model_id)
    processor = Sam3Processor.from_pretrained(model_id)
    model.to(device_name)
    model.eval()

    empty_count = 0
    saved_count = 0
    total_batches = math.ceil(len(items) / max(1, batch_size))

    for batch in tqdm(_chunked(items, batch_size), total=total_batches, desc="SAM3 masks"):
        images = []
        for item in batch:
            with Image.open(item.img_path) as img_file:
                img = img_file.convert("RGB")
            if bbox_enabled:
                img = _crop_image(img, item.bbox)
            images.append(img)

        image_inputs = processor(images=images, return_tensors="pt")
        image_inputs = image_inputs.to(device_name)
        target_sizes = image_inputs.get("original_sizes")
        if hasattr(target_sizes, "tolist"):
            target_sizes = target_sizes.tolist()

        with torch.inference_mode():
            vision_embeds = model.get_vision_features(pixel_values=image_inputs.pixel_values)

        union_masks: list[np.ndarray | None] = [None for _ in images]
        for prompt in prompts:
            text_inputs = processor(text=[prompt] * len(images), return_tensors="pt").to(device_name)
            with torch.inference_mode():
                outputs = model(vision_embeds=vision_embeds, **text_inputs)
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=score_threshold,
                mask_threshold=mask_threshold,
                target_sizes=target_sizes,
            )
            for idx, result in enumerate(results):
                mask = _union_instance_masks(result)
                if mask is None:
                    continue
                if union_masks[idx] is None:
                    union_masks[idx] = mask
                else:
                    union_masks[idx] = np.logical_or(union_masks[idx], mask)

        for idx, item in enumerate(batch):
            mask = union_masks[idx]
            if mask is None or not mask.any():
                empty_count += 1
                if empty_policy == "error":
                    raise ValueError(f"SAM3 returned no masks for {item.rel_path}")
                height, width = images[idx].size[1], images[idx].size[0]
                mask = np.ones((height, width), dtype=bool)

            item.mask_path.parent.mkdir(parents=True, exist_ok=True)
            mask_img = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
            mask_img.save(item.mask_path)
            saved_count += 1

    typer.secho(f"Saved {saved_count} mask(s).", fg=typer.colors.GREEN)
    if empty_count:
        typer.secho(f"Empty masks replaced: {empty_count}", fg=typer.colors.YELLOW)
