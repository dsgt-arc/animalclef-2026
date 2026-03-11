#!/usr/bin/env python3
from __future__ import annotations

"""
Single-script salamander segmentation pipeline.

Prompts SAM3 with positive/negative text concepts, cleans masks, and exports YOLO labels.

Usage:
    python scripts/segmentation/segment_salamanders.py \
      --root-dir ~/scratch/animalclef2026 \
      --output-dir experiments/salamander-seg/output \
      --device 0

    # Quick smoke test
    python scripts/segmentation/segment_salamanders.py \
      --root-dir ~/scratch/animalclef2026 --limit 4
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Salamander segmentation pipeline.")
    p.add_argument("--root-dir", type=str, default="~/scratch/animalclef2026",
                   help="AnimalCLEF data root containing metadata.csv.")
    p.add_argument("--output-dir", type=str, default="experiments/salamander-seg/output",
                   help="Output directory for masks + YOLO dataset.")
    p.add_argument("--device", type=str, default="0",
                   help="GPU device (e.g. 0, cpu, cuda:0).")
    p.add_argument("--limit", type=int, default=0,
                   help="Image cap for testing (0 = all).")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing files.")
    p.add_argument(
        "--positive-prompts",
        nargs="+",
        default=["salamander"],
        help=(
            "Positive text prompts to union into the foreground mask. "
            "Example: --positive-prompts salamander 'salamander legs' 'salamander tail'"
        ),
    )
    p.add_argument(
        "--negative-prompts",
        nargs="+",
        default=[],
        help=(
            "Negative text prompts to subtract from the foreground mask. "
            "Example: --negative-prompts background hands grass dirt ground soil"
        ),
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Stage 1: Build manifests
# ---------------------------------------------------------------------------

def build_manifests(root_dir: Path, output_dir: Path) -> dict[str, Path]:
    """Read metadata.csv, filter SalamanderID2025, split into manifests."""
    manifests_dir = output_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(root_dir / "metadata.csv")
    df = meta[meta["dataset"].astype(str) == "SalamanderID2025"].copy()
    if df.empty:
        raise RuntimeError("No rows found for dataset=SalamanderID2025")

    train_all = df[df["split"].astype(str) == "train"].reset_index(drop=True)
    test_all = df[df["split"].astype(str) == "test"].reset_index(drop=True)

    # Identity-split train into seg_train / seg_val (80/20)
    labeled = train_all.dropna(subset=["identity"]).reset_index(drop=True)
    ids = sorted(labeled["identity"].astype(str).unique().tolist())
    rng = np.random.default_rng(42)
    rng.shuffle(ids)
    n_val = max(1, min(len(ids) - 1, round(0.20 * len(ids))))
    val_ids = set(ids[:n_val])

    id_series = labeled["identity"].astype(str)
    seg_train = labeled[~id_series.isin(val_ids)].reset_index(drop=True)
    seg_val = labeled[id_series.isin(val_ids)].reset_index(drop=True)

    paths = {}
    for name, frame in [
        ("train_all", train_all),
        ("test_all", test_all),
        ("train_seg_train", seg_train),
        ("train_seg_val", seg_val),
    ]:
        p = manifests_dir / f"{name}.csv"
        frame.to_csv(p, index=False)
        paths[name] = p

    print(f"[manifests] train={len(train_all)}  test={len(test_all)}  "
          f"seg_train={len(seg_train)}  seg_val={len(seg_val)}")
    return paths


# ---------------------------------------------------------------------------
# Stage 2: SAM3 inference
# ---------------------------------------------------------------------------

def _load_sam3(device_str: str):
    """Load Sam3Model + Sam3Processor onto the requested device."""
    import torch
    from transformers import Sam3Model, Sam3Processor

    processor = Sam3Processor.from_pretrained("facebook/sam3", trust_remote_code=True)
    model = Sam3Model.from_pretrained("facebook/sam3", trust_remote_code=True)

    if device_str == "cpu":
        dev = torch.device("cpu")
    elif device_str.isdigit() and torch.cuda.is_available():
        dev = torch.device(f"cuda:{device_str}")
    elif device_str.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device_str)
    else:
        dev = torch.device("cpu")

    model.to(dev)
    model.eval()
    return processor, model, dev


def _move_batch_to_device(batch, device):
    """Move a BatchFeature/dict of tensors to the selected device."""
    if hasattr(batch, "to"):
        return batch.to(device)
    for k, v in list(batch.items()):
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    return batch


def _to_mask_list(masks) -> list:
    """Normalize model postprocess output to a list of masks."""
    if masks is None:
        return []
    if isinstance(masks, (list, tuple)):
        return list(masks)
    if hasattr(masks, "shape") and len(masks.shape) >= 3:
        try:
            return [masks[i] for i in range(int(masks.shape[0]))]
        except Exception:
            return [masks]
    return [masks]


def _to_binary(raw_mask, h: int, w: int) -> np.ndarray:
    if hasattr(raw_mask, "detach"):
        arr = raw_mask.detach().cpu().numpy()
    else:
        arr = np.asarray(raw_mask)
    arr = np.squeeze(arr)
    if arr.shape != (h, w):
        arr = cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    return (arr > 0).astype(np.uint8) * 255


def _run_prompt_mask(
    processor,
    model,
    device,
    pil_img: Image.Image,
    prompt: str,
    vision_embeds=None,
    target_sizes=None,
) -> np.ndarray:
    """Run one SAM3 prompt and return union of all predicted instance masks."""
    import torch

    h, w = pil_img.height, pil_img.width
    if vision_embeds is None:
        inputs = processor(images=pil_img, text=prompt, return_tensors="pt")
        inputs = _move_batch_to_device(inputs, device)
        with torch.no_grad():
            outputs = model(**inputs)
        original_sizes = inputs.get("original_sizes") if hasattr(inputs, "get") else None
        target_sizes = original_sizes.tolist() if hasattr(original_sizes, "tolist") else [[h, w]]
    else:
        text_inputs = processor(text=prompt, return_tensors="pt")
        text_inputs = _move_batch_to_device(text_inputs, device)
        with torch.no_grad():
            outputs = model(vision_embeds=vision_embeds, **text_inputs)
        if target_sizes is None:
            target_sizes = [[h, w]]

    processed = processor.post_process_instance_segmentation(
        outputs=outputs, threshold=0.5, mask_threshold=0.5,
        target_sizes=target_sizes,
    )

    if not processed or processed[0] is None:
        return np.zeros((h, w), dtype=np.uint8)

    mask_items = _to_mask_list(processed[0].get("masks", []))
    if not mask_items:
        return np.zeros((h, w), dtype=np.uint8)

    merged = np.zeros((h, w), dtype=np.uint8)
    for raw in mask_items:
        merged = np.maximum(merged, _to_binary(raw, h, w))

    return merged


def _infer_mask(
    processor,
    model,
    device,
    pil_img: Image.Image,
    positive_prompts: list[str],
    negative_prompts: list[str],
) -> np.ndarray:
    """
    Run SAM3 across multiple positive and negative text prompts.

    Final mask = union(positive prompt masks) minus union(negative prompt masks).
    """
    import torch

    h, w = pil_img.height, pil_img.width
    pos_prompts = list(dict.fromkeys([p.strip() for p in positive_prompts if str(p).strip()]))
    neg_prompts = list(dict.fromkeys([p.strip() for p in negative_prompts if str(p).strip()]))
    if not pos_prompts:
        return np.zeros((h, w), dtype=np.uint8)

    # Reuse vision embeddings across multiple text prompts when available.
    vision_embeds = None
    target_sizes = [[h, w]]
    try:
        img_inputs = processor(images=pil_img, return_tensors="pt")
        img_inputs = _move_batch_to_device(img_inputs, device)
        original_sizes = img_inputs.get("original_sizes") if hasattr(img_inputs, "get") else None
        if hasattr(original_sizes, "tolist"):
            target_sizes = original_sizes.tolist()
        if hasattr(model, "get_vision_features"):
            pixel_values = img_inputs.get("pixel_values") if hasattr(img_inputs, "get") else None
            if pixel_values is None and hasattr(img_inputs, "pixel_values"):
                pixel_values = img_inputs.pixel_values
            if pixel_values is not None:
                with torch.no_grad():
                    vision_embeds = model.get_vision_features(pixel_values=pixel_values)
    except Exception:
        vision_embeds = None

    pos_mask = np.zeros((h, w), dtype=np.uint8)
    for prompt in pos_prompts:
        prompt_mask = _run_prompt_mask(
            processor=processor,
            model=model,
            device=device,
            pil_img=pil_img,
            prompt=prompt,
            vision_embeds=vision_embeds,
            target_sizes=target_sizes,
        )
        pos_mask = np.maximum(pos_mask, prompt_mask)

    if not neg_prompts:
        return pos_mask

    neg_mask = np.zeros((h, w), dtype=np.uint8)
    for prompt in neg_prompts:
        prompt_mask = _run_prompt_mask(
            processor=processor,
            model=model,
            device=device,
            pil_img=pil_img,
            prompt=prompt,
            vision_embeds=vision_embeds,
            target_sizes=target_sizes,
        )
        neg_mask = np.maximum(neg_mask, prompt_mask)

    final_mask = np.where((pos_mask > 0) & (neg_mask == 0), 255, 0).astype(np.uint8)

    # Guard against over-aggressive negatives wiping the whole foreground.
    if np.count_nonzero(final_mask) == 0 and np.count_nonzero(pos_mask) > 0:
        return pos_mask

    return final_mask


def run_inference(
    manifests: dict[str, Path],
    root_dir: Path,
    output_dir: Path,
    device_str: str,
    limit: int,
    overwrite: bool,
    positive_prompts: list[str],
    negative_prompts: list[str],
) -> None:
    """Run SAM3 on train + test images, save binary mask PNGs."""
    processor, model, device = _load_sam3(device_str)
    print(f"[inference] positive_prompts={positive_prompts}")
    print(f"[inference] negative_prompts={negative_prompts}")

    for split, manifest_key in [("train", "train_all"), ("test", "test_all")]:
        df = pd.read_csv(manifests[manifest_key])
        if limit > 0:
            df = df.head(limit)

        mask_dir = output_dir / "masks" / split
        mask_dir.mkdir(parents=True, exist_ok=True)

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"sam3:{split}"):
            image_id = str(row.get("image_id", Path(str(row["path"])).stem))
            mask_path = mask_dir / f"{image_id}.png"
            if mask_path.exists() and not overwrite:
                continue

            img_path = root_dir / str(row["path"])
            if not img_path.exists():
                continue

            pil = Image.open(img_path).convert("RGB")
            mask = _infer_mask(
                processor=processor,
                model=model,
                device=device,
                pil_img=pil,
                positive_prompts=positive_prompts,
                negative_prompts=negative_prompts,
            )
            cv2.imwrite(str(mask_path), mask)

        print(f"[inference] {split}: {len(df)} images -> {mask_dir}")


# ---------------------------------------------------------------------------
# Stage 3: Clean masks
# ---------------------------------------------------------------------------

def _largest_component(mask_u8: np.ndarray) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return np.zeros_like(mask_u8)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best).astype(np.uint8) * 255


def clean_masks(output_dir: Path) -> None:
    """Apply morphological cleanup to all mask PNGs in-place."""
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    for split in ["train", "test"]:
        mask_dir = output_dir / "masks" / split
        if not mask_dir.exists():
            continue

        mask_files = sorted(mask_dir.glob("*.png"))
        for mf in tqdm(mask_files, desc=f"clean:{split}"):
            mask = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue

            mask = np.where(mask > 127, 255, 0).astype(np.uint8)

            # 1. Morphological open — remove tiny speck artifacts
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

            # 2. Keep largest connected component
            mask = _largest_component(mask)

            # 3. Morphological close — fill small holes
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

            # 4. Gaussian blur + re-threshold — smooth jagged edges
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=3)
            mask = np.where(mask > 127, 255, 0).astype(np.uint8)

            cv2.imwrite(str(mf), mask)

        print(f"[clean] {split}: {len(mask_files)} masks cleaned")


# ---------------------------------------------------------------------------
# Stage 4: Export YOLO labels
# ---------------------------------------------------------------------------

def export_yolo(
    manifests: dict[str, Path],
    root_dir: Path,
    output_dir: Path,
    overwrite: bool,
) -> None:
    """Convert masks to YOLO segmentation labels + dataset config."""
    yolo_dir = output_dir / "yolo_dataset"
    mask_dir = output_dir / "masks" / "train"

    for split_name, manifest_key in [("train", "train_seg_train"), ("val", "train_seg_val")]:
        df = pd.read_csv(manifests[manifest_key])

        images_dir = yolo_dir / "images" / split_name
        labels_dir = yolo_dir / "labels" / split_name
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        n_labels = 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"yolo:{split_name}"):
            image_id = str(row.get("image_id", Path(str(row["path"])).stem))
            src_path = root_dir / str(row["path"])
            if not src_path.exists():
                continue

            # Symlink image
            ext = src_path.suffix.lower() or ".jpg"
            dst_img = images_dir / f"{image_id}{ext}"
            if not dst_img.exists() or overwrite:
                if dst_img.exists() or dst_img.is_symlink():
                    dst_img.unlink()
                os.symlink(src_path.resolve(), dst_img)

            # Load mask and extract contour
            mask_path = mask_dir / f"{image_id}.png"
            dst_lbl = labels_dir / f"{image_id}.txt"

            if not mask_path.exists():
                dst_lbl.write_text("", encoding="utf-8")
                continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                dst_lbl.write_text("", encoding="utf-8")
                continue

            mask = np.where(mask > 127, 255, 0).astype(np.uint8)
            h, w = mask.shape[:2]

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                dst_lbl.write_text("", encoding="utf-8")
                continue

            # Keep largest contour only
            contour = max(contours, key=cv2.contourArea)
            contour = cv2.approxPolyDP(contour, epsilon=2.0, closed=True)
            pts = contour.reshape(-1, 2)

            if pts.shape[0] < 3:
                dst_lbl.write_text("", encoding="utf-8")
                continue

            # Normalize to [0,1] and write YOLO label
            coords = []
            for x, y in pts:
                coords.append(f"{np.clip(x / max(1, w - 1), 0, 1):.6f}")
                coords.append(f"{np.clip(y / max(1, h - 1), 0, 1):.6f}")

            dst_lbl.write_text(f"0 {' '.join(coords)}", encoding="utf-8")
            n_labels += 1

        print(f"[yolo] {split_name}: {n_labels} labels written")

    # Write dataset config YAML
    yaml_path = yolo_dir / "salamander_seg.yaml"
    data_yaml = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "salamander"},
    }
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    print(f"[yolo] config: {yaml_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    root_dir = Path(args.root_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()

    if not (root_dir / "metadata.csv").exists():
        raise FileNotFoundError(f"metadata.csv not found in {root_dir}")

    print("=== Stage 1: Build manifests ===")
    manifests = build_manifests(root_dir, output_dir)

    print("\n=== Stage 2: SAM3 inference ===")
    run_inference(
        manifests=manifests,
        root_dir=root_dir,
        output_dir=output_dir,
        device_str=args.device,
        limit=args.limit,
        overwrite=args.overwrite,
        positive_prompts=args.positive_prompts,
        negative_prompts=args.negative_prompts,
    )

    print("\n=== Stage 3: Clean masks ===")
    clean_masks(output_dir)

    print("\n=== Stage 4: Export YOLO labels ===")
    export_yolo(manifests, root_dir, output_dir, args.overwrite)

    print("\n[done] Pipeline complete.")
    print(f"  masks:   {output_dir / 'masks'}")
    print(f"  yolo:    {output_dir / 'yolo_dataset'}")
    print(f"  config:  {output_dir / 'yolo_dataset' / 'salamander_seg.yaml'}")


if __name__ == "__main__":
    main()
