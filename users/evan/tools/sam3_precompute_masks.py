#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

TOOLS_DIR = Path(__file__).resolve().parent
EVAN_DIR = TOOLS_DIR.parent
SRC_DIR = EVAN_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wildfusion_baseline.dataset_registry import canonical_dataset_name, dataset_slug
from wildfusion_baseline.image_dataset import default_sam3_prompts


COCO_ANN_RELATIVE = {
    "WhaleSharkID": Path("whaleshark.coco/annotations/instances_train2020.json"),
    "GiraffeZebraID": Path("gzgc.coco/annotations/instances_train2020.json"),
}


@dataclass
class PromptEntry:
    text: str
    boxes_xyxy: list[list[float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute SAM3 masks with text+box prompts.",
    )
    parser.add_argument(
        "--dataset",
        default="WhaleSharkID",
        help="Dataset name or alias (WhaleSharkID, GiraffeZebraID, whaleshark, gzgc).",
    )
    parser.add_argument(
        "--data-root",
        default="~/scratch/animalclef",
        help="Root directory containing dataset folders.",
    )
    parser.add_argument(
        "--mask-prompt",
        default="auto",
        help="Prompt text or comma-separated prompts. Use 'auto' for dataset defaults.",
    )
    parser.add_argument(
        "--model-id",
        default="facebook/sam3",
        help="Hugging Face model id to load.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to run SAM3 on (auto, cpu, cuda, cuda:0).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.5,
        help="Score threshold for SAM3 instance filtering.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Mask threshold for SAM3 binarization.",
    )
    parser.add_argument(
        "--bbox-pad",
        type=float,
        default=0.0,
        help="Fractional padding to expand bounding boxes.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N images (0 = all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute masks even if outputs already exist.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=25,
        help="Log progress every N images.",
    )
    return parser.parse_args()


def normalize_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def prompt_from_category(name: str) -> str | None:
    norm = normalize_label(name)
    if "giraffe" in norm:
        return "giraffe"
    if "zebra" in norm:
        return "zebra"
    return None


def parse_prompt_list(raw: str) -> list[str]:
    parts = [part.strip() for part in raw.split(",")]
    prompts = [part for part in parts if part]
    if not prompts:
        raise ValueError("mask_prompt is empty")
    return prompts


def resolve_prompts(mask_prompt: str | None, dataset_name: str) -> tuple[str, list[str]]:
    if not mask_prompt or mask_prompt.strip().lower() == "auto":
        prompts = default_sam3_prompts(dataset_name)
        if not prompts:
            raise ValueError(f"No default SAM3 prompts for dataset {dataset_name}")
        return "auto", prompts
    prompt_key = mask_prompt.strip()
    prompts = parse_prompt_list(prompt_key)
    return prompt_key, prompts


def load_coco_annotations(ann_path: Path):
    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    img_by_id = {img["id"]: img for img in images}
    ann_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in annotations:
        ann_by_image[ann["image_id"]].append(ann)

    cat_id_to_name = {cat["id"]: cat.get("name", str(cat.get("id"))) for cat in categories}
    return img_by_id, ann_by_image, cat_id_to_name


def bbox_xywh_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def clamp_bbox_xyxy(
    bbox: list[float],
    width: int,
    height: int,
    pad: float,
) -> list[float]:
    x1, y1, x2, y2 = bbox
    if pad > 0:
        dx = (x2 - x1) * pad
        dy = (y2 - y1) * pad
        x1 -= dx
        x2 += dx
        y1 -= dy
        y2 += dy
    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))
    if x2 <= x1:
        x2 = min(float(width), x1 + 1.0)
    if y2 <= y1:
        y2 = min(float(height), y1 + 1.0)
    return [x1, y1, x2, y2]


def validate_bbox(ann: dict) -> None:
    bbox = ann.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Invalid bbox format in annotation: {bbox}")
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid bbox size in annotation: {bbox}")


def build_prompt_entries(
    dataset_name: str,
    prompts: list[str],
    ann_list: list[dict],
    cat_id_to_name: dict[int, str],
    image_size: tuple[int, int],
    bbox_pad: float,
) -> tuple[list[PromptEntry], list[list[float]]]:
    width, height = image_size
    converted: list[tuple[dict, list[float]]] = []
    for ann in ann_list:
        validate_bbox(ann)
        box = clamp_bbox_xyxy(bbox_xywh_to_xyxy(ann["bbox"]), width, height, bbox_pad)
        converted.append((ann, box))

    all_boxes = [box for _, box in converted]
    if dataset_name == "GiraffeZebraID":
        boxes_by_prompt = {prompt: [] for prompt in prompts}
        unknown_boxes: list[list[float]] = []
        for ann, box in converted:
            cat_name = cat_id_to_name.get(ann.get("category_id"), "")
            prompt = prompt_from_category(cat_name)
            if prompt and prompt in boxes_by_prompt:
                boxes_by_prompt[prompt].append(box)
            elif len(prompts) == 1:
                boxes_by_prompt[prompts[0]].append(box)
            else:
                unknown_boxes.append(box)
        if unknown_boxes and prompts:
            boxes_by_prompt[prompts[0]].extend(unknown_boxes)
        entries = [PromptEntry(text=prompt, boxes_xyxy=boxes_by_prompt[prompt]) for prompt in prompts]
        return entries, all_boxes

    entries = [PromptEntry(text=prompt, boxes_xyxy=all_boxes) for prompt in prompts]
    return entries, all_boxes


def resolve_image_path(coco_root: Path, file_name: str) -> Path:
    candidate = coco_root / file_name
    if candidate.exists():
        return candidate

    for sub in ["images", "train", "train2020", "val", "val2020", "data"]:
        alt = coco_root / sub / file_name
        if alt.exists():
            return alt

    base = Path(file_name).name
    matches = list(coco_root.rglob(base))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Could not resolve image path for {file_name}")


def prepare_inputs(image: Image.Image, entries: list[PromptEntry]):
    if not entries:
        raise ValueError("No prompts provided")
    images = [image] * len(entries)
    texts = [entry.text for entry in entries]
    input_boxes: list[list[list[float]] | None] = []
    input_labels: list[list[int] | None] = []
    any_boxes = False
    for entry in entries:
        if entry.boxes_xyxy:
            input_boxes.append(entry.boxes_xyxy)
            input_labels.append([1] * len(entry.boxes_xyxy))
            any_boxes = True
        else:
            input_boxes.append(None)
            input_labels.append(None)
    if not any_boxes:
        raise ValueError("No bounding boxes available for prompts")
    return images, texts, input_boxes, input_labels


def union_masks(results: list[dict]) -> np.ndarray:
    union_mask: np.ndarray | None = None
    for result in results:
        masks = result["masks"].detach().cpu().numpy().astype(bool)
        if masks.size == 0:
            continue
        merged = masks.any(axis=0)
        union_mask = merged if union_mask is None else (union_mask | merged)
    if union_mask is None:
        raise ValueError("SAM3 produced no masks")
    if not union_mask.any():
        raise ValueError("SAM3 produced only empty masks")
    return union_mask


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    img.save(path)


def save_overlay(image: Image.Image, mask: np.ndarray, boxes: list[list[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = image.convert("RGBA")
    mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    color_layer = Image.new("RGBA", image.size, (46, 204, 113, 120))
    overlay = Image.composite(color_layer, overlay, mask_img)
    draw = ImageDraw.Draw(overlay)
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=(231, 76, 60, 255), width=2)
    overlay.convert("RGB").save(path)


def write_scores(
    handle,
    dataset_name: str,
    image_id: int,
    rel_path: Path,
    prompt_key: str,
    entries: list[PromptEntry],
    results: list[dict],
    runtime_s: float,
) -> None:
    for entry, result in zip(entries, results):
        masks = result["masks"].detach().cpu()
        boxes = result["boxes"].detach().cpu()
        scores = result["scores"].detach().cpu()
        count = int(masks.shape[0])
        for idx in range(count):
            record = {
                "dataset": dataset_name,
                "image_id": int(image_id),
                "relative_path": str(rel_path),
                "prompt": entry.text,
                "mask_prompt": prompt_key,
                "score": float(scores[idx].item()),
                "pred_box": [float(v) for v in boxes[idx].tolist()],
                "mask_area": int(masks[idx].sum().item()),
                "runtime_s": float(runtime_s),
                "num_masks": count,
            }
            handle.write(json.dumps(record) + "\n")


def resolve_device(device_name: str):
    if device_name != "auto":
        return device_name
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> int:
    args = parse_args()

    dataset_name = canonical_dataset_name(args.dataset)
    if dataset_name not in COCO_ANN_RELATIVE:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    data_root = Path(args.data_root).expanduser()
    dataset_dir = data_root / dataset_slug(dataset_name)
    ann_path = dataset_dir / COCO_ANN_RELATIVE[dataset_name]
    if not ann_path.is_file():
        raise FileNotFoundError(f"COCO annotations not found: {ann_path}")

    prompt_key, prompts = resolve_prompts(args.mask_prompt, dataset_name)

    coco_root = ann_path.parent.parent
    img_by_id, ann_by_image, cat_id_to_name = load_coco_annotations(ann_path)
    image_ids = sorted(img_by_id.keys(), key=lambda idx: img_by_id[idx]["file_name"])
    if args.limit and args.limit > 0:
        image_ids = image_ids[: args.limit]

    missing = [img_id for img_id in image_ids if not ann_by_image.get(img_id)]
    if missing:
        raise ValueError(f"Missing bbox coverage for {len(missing)} images.")

    mask_dir = data_root / "processed" / dataset_slug(dataset_name) / "masks" / "sam3" / prompt_key
    overlay_dir = data_root / "scratch" / "sam3_overlays" / dataset_slug(dataset_name) / prompt_key
    mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    scores_path = mask_dir / "scores.jsonl"
    if args.overwrite and scores_path.exists():
        scores_path.unlink()

    from huggingface_hub import HfFolder
    try:
        from transformers import Sam3Model, Sam3Processor
    except ImportError as exc:
        raise ImportError(
            "Sam3Model is not available in this transformers build. "
            "Install transformers from the main branch: "
            "pip install -U git+https://github.com/huggingface/transformers"
        ) from exc

    if not HfFolder.get_token():
        print(
            "Warning: no Hugging Face token found. Run 'huggingface-cli login' if model access fails.",
            file=sys.stderr,
        )

    device = resolve_device(args.device)
    torch_device = torch.device(device)
    dtype = torch.float16 if torch_device.type == "cuda" else torch.float32

    model = Sam3Model.from_pretrained(args.model_id, torch_dtype=dtype).to(torch_device).eval()
    processor = Sam3Processor.from_pretrained(args.model_id)

    total = len(image_ids)
    with scores_path.open("a", encoding="utf-8") as scores_f:
        for idx, image_id in enumerate(image_ids, start=1):
            img_info = img_by_id[image_id]
            file_name = img_info["file_name"]
            file_path = Path(file_name)
            if file_path.parts and file_path.parts[0] == coco_root.name:
                rel_path = file_path
                image_path = coco_root.parent / file_path
            else:
                rel_path = Path(coco_root.name) / file_path
                image_path = resolve_image_path(coco_root, file_name)

            mask_path = mask_dir / rel_path.with_suffix(".png")
            overlay_path = overlay_dir / rel_path.with_suffix(".png")

            if mask_path.exists() and not args.overwrite:
                if not overlay_path.exists():
                    image = Image.open(image_path).convert("RGB")
                    mask = np.array(Image.open(mask_path).convert("L")) > 0
                    save_overlay(image, mask, [], overlay_path)
                continue

            image = Image.open(image_path).convert("RGB")
            width, height = image.size

            ann_list = ann_by_image.get(image_id, [])
            entries, overlay_boxes = build_prompt_entries(
                dataset_name,
                prompts,
                ann_list,
                cat_id_to_name,
                (width, height),
                args.bbox_pad,
            )
            images, texts, input_boxes, input_labels = prepare_inputs(image, entries)

            start = time.time()
            inputs = processor(
                images=images,
                text=texts,
                input_boxes=input_boxes,
                input_boxes_labels=input_labels,
                return_tensors="pt",
            ).to(torch_device)
            with torch.inference_mode():
                outputs = model(**inputs)
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=args.score_threshold,
                mask_threshold=args.mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist(),
            )
            runtime_s = time.time() - start

            mask = union_masks(results)
            save_mask(mask, mask_path)
            save_overlay(image, mask, overlay_boxes, overlay_path)
            write_scores(
                scores_f,
                dataset_name,
                image_id,
                rel_path,
                prompt_key,
                entries,
                results,
                runtime_s,
            )
            scores_f.flush()

            if args.log_every and idx % args.log_every == 0:
                print(f"[{idx}/{total}] processed {file_name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
