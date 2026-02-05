from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from wildlife_tools.data import ImageDataset

from .dataset_registry import canonical_dataset_name, dataset_slug

BBOX_DATASETS = {"WhaleSharkID", "GiraffeZebraID"}
MASK_SOURCE_OPTIONS = {"none", "sam3"}
MASK_MODE_OPTIONS = {"mask", "mask-crop"}
DEFAULT_SAM3_PROMPTS = {
    "WhaleSharkID": [
        "whale shark",
    ],
    "GiraffeZebraID": [
        "giraffe",
        "zebra",
    ],
}


def should_use_bbox(dataset_name: str, use_bbox: bool) -> bool:
    if not use_bbox:
        return False
    return canonical_dataset_name(dataset_name) in BBOX_DATASETS


def default_sam3_prompts(dataset_name: str) -> list[str] | None:
    canonical = canonical_dataset_name(dataset_name)
    prompts = DEFAULT_SAM3_PROMPTS.get(canonical)
    if not prompts:
        return None
    return list(prompts)


def default_sam3_prompt_key(dataset_name: str) -> str | None:
    if default_sam3_prompts(dataset_name) is None:
        return None
    return "auto"


def resolve_mask_settings(
    mask_source: str | None,
    mask_mode: str | None,
    mask_prompt: str | None,
    use_bbox: bool,
    dataset_name: str,
) -> tuple[str, str | None, str | None]:
    source = (mask_source or "none").strip().lower()
    if source not in MASK_SOURCE_OPTIONS:
        raise ValueError(f"Unsupported mask_source: {mask_source!r}. Use one of: {sorted(MASK_SOURCE_OPTIONS)}")
    if source == "none":
        return source, None, None

    mode = (mask_mode or "mask").strip().lower()
    if mode not in MASK_MODE_OPTIONS:
        raise ValueError(f"Unsupported mask_mode: {mask_mode!r}. Use one of: {sorted(MASK_MODE_OPTIONS)}")
    prompt_value = str(mask_prompt).strip() if mask_prompt is not None else ""
    if not prompt_value or prompt_value.lower() == "auto":
        prompt_key = default_sam3_prompt_key(dataset_name)
        if prompt_key is None:
            raise ValueError("mask_prompt is required when mask_source is 'sam3'")
        return source, mode, prompt_key
    return source, mode, prompt_value


def resolve_mask_cache_dir(
    data_root: str,
    dataset_name: str,
    mask_prompt: str,
    mask_cache_dir: str | None,
    use_bbox: bool = False,
) -> Path:
    if mask_cache_dir:
        return Path(mask_cache_dir).expanduser()
    bbox_suffix = "bbox" if should_use_bbox(dataset_name, use_bbox) else ""
    return (
        Path(str(data_root)).expanduser()
        / "processed"
        / dataset_slug(dataset_name)
        / "masks"
        / "sam3"
        / mask_prompt
        / bbox_suffix
    )


def mask_suffix_for_output(
    mask_source: str | None,
    mask_mode: str | None,
    mask_prompt: str | None,
    dataset_name: str,
) -> str:
    source, mode, prompt = resolve_mask_settings(
        mask_source,
        mask_mode,
        mask_prompt,
        use_bbox=False,
        dataset_name=dataset_name,
    )
    if source == "none":
        return ""
    if prompt is None:
        raise ValueError("mask_prompt is required when mask_source is 'sam3'")
    prompt_slug = _slugify_prompt(str(prompt))
    return f"_mask-{source}-{mode}-{prompt_slug}"


def _slugify_prompt(prompt: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", prompt.strip().lower()).strip("-")
    return slug or "prompt"


def validate_bbox_coverage(df: pd.DataFrame, dataset_name: str) -> None:
    if "bbox" not in df.columns:
        raise ValueError(
            f"Dataset {dataset_name} is missing a 'bbox' column required for bbox cropping."
        )

    missing_count: int = int(df["bbox"].isna().sum())
    if missing_count > 0:  # type: ignore
        raise ValueError(
            f"Dataset {dataset_name} has {missing_count} entries without bounding boxes."
        )

    invalid_count: int = int(df["bbox"].apply(_bbox_invalid).sum())
    if invalid_count > 0:  # type: ignore
        raise ValueError(
            f"Dataset {dataset_name} has {invalid_count} invalid bounding boxes."
        )


def _bbox_invalid(bbox: Sequence[float] | None) -> bool:
    try:
        x, y, w, h = _coerce_bbox(bbox)
    except (TypeError, ValueError):
        return True
    return w <= 0 or h <= 0


def _coerce_bbox(bbox: Sequence[float] | None) -> tuple[float, float, float, float]:
    if bbox is None:
        raise ValueError("bbox is None")
    if not isinstance(bbox, Iterable):
        raise ValueError("bbox is not iterable")
    if len(bbox) != 4:
        raise ValueError("bbox does not have 4 entries")
    x, y, w, h = (float(v) for v in bbox)
    if any(math.isnan(v) for v in (x, y, w, h)):
        raise ValueError("bbox contains NaN")
    return x, y, w, h


def _crop_image(img, bbox: Sequence[float]):
    x, y, w, h = _coerce_bbox(bbox)
    left = max(0, int(math.floor(x)))
    top = max(0, int(math.floor(y)))
    right = min(img.width, int(math.ceil(x + w)))
    bottom = min(img.height, int(math.ceil(y + h)))
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid bbox crop region: {bbox}")
    return img.crop((left, top, right, bottom))


class BBoxImageDataset(ImageDataset):
    def __init__(
        self,
        metadata: pd.DataFrame,
        root: str | None = None,
        transform=None,
        col_path: str = "path",
        col_label: str = "identity",
        bbox_col: str = "bbox",
        load_label: bool = True,
    ):
        super().__init__(
            metadata,
            root=root,
            transform=transform,
            col_path=col_path,
            col_label=col_label,
            load_label=load_label,
        )
        self._bboxes = self.metadata[bbox_col].tolist()

    def __getitem__(self, idx: int):
        data = self.metadata.iloc[idx]
        if self.root:
            img_path = os.path.join(self.root, data[self.col_path])
        else:
            img_path = data[self.col_path]
        img = self.get_image(img_path)
        img = _crop_image(img, self._bboxes[idx])

        if self.transform:
            img = self.transform(img)

        if self.load_label:
            return img, self.labels[idx]
        return img


class MaskedImageDataset(ImageDataset):
    def __init__(
        self,
        metadata: pd.DataFrame,
        root: str | None,
        dataset_name: str,
        mask_mode: str,
        mask_prompt: str,
        mask_cache_dir: str | None,
        data_root: str,
        use_bbox: bool = False,
        bbox_col: str = "bbox",
        transform=None,
        col_path: str = "path",
        col_label: str = "identity",
        load_label: bool = True,
    ):
        super().__init__(
            metadata,
            root=root,
            transform=transform,
            col_path=col_path,
            col_label=col_label,
            load_label=load_label,
        )
        self._dataset_name = dataset_name
        self._mask_mode = mask_mode
        self._mask_prompt = mask_prompt
        self._use_bbox = should_use_bbox(dataset_name, use_bbox)
        if self._use_bbox:
            validate_bbox_coverage(metadata, canonical_dataset_name(dataset_name))
            self._bboxes = metadata[bbox_col].tolist()
        else:
            self._bboxes = None
        self._mask_cache_dir = resolve_mask_cache_dir(
            data_root,
            dataset_name,
            mask_prompt,
            mask_cache_dir,
            use_bbox=self._use_bbox,
        )
        self._mask_paths = self._build_mask_paths()
        self._validate_mask_coverage()

    def _build_mask_paths(self) -> list[Path]:
        mask_paths: list[Path] = []
        for _, row in self.metadata.iterrows():
            rel_path = str(row[self.col_path])
            mask_rel = str(Path(rel_path).with_suffix(".png"))
            mask_paths.append(self._mask_cache_dir / mask_rel)
        return mask_paths

    def _validate_mask_coverage(self) -> None:
        for idx, mask_path in enumerate(self._mask_paths):
            if not mask_path.is_file():
                image_path = self.metadata.iloc[idx][self.col_path]
                raise ValueError(
                    f"Missing SAM3 mask for {image_path!r}. Expected: {mask_path}"
                )

    def __getitem__(self, idx: int):
        data = self.metadata.iloc[idx]
        if self.root:
            img_path = os.path.join(self.root, data[self.col_path])
        else:
            img_path = data[self.col_path]
        img = self.get_image(img_path)
        if self._use_bbox and self._bboxes is not None:
            img = _crop_image(img, self._bboxes[idx])

        mask_path = self._mask_paths[idx]
        mask_img = Image.open(mask_path).convert("L")
        if mask_img.size != img.size:
            raise ValueError(
                f"Mask size mismatch for {img_path!r}: mask {mask_img.size} vs image {img.size}. "
                "Ensure SAM3 masks were generated with the same bbox setting."
            )

        mask = np.array(mask_img) > 0
        if not mask.any():
            raise ValueError(f"Empty SAM3 mask for {img_path!r} at {mask_path}")

        if self._mask_mode == "mask":
            img = _apply_mask(img, mask)
        elif self._mask_mode == "mask-crop":
            img = _crop_to_mask(img, mask)
        else:
            raise ValueError(f"Unknown mask_mode: {self._mask_mode!r}")

        if self.transform:
            img = self.transform(img)

        if self.load_label:
            return img, self.labels[idx]
        return img


def build_image_dataset(
    df: pd.DataFrame,
    root: str | None,
    data_root: str,
    dataset_name: str,
    use_bbox: bool,
    mask_source: str | None = None,
    mask_mode: str | None = None,
    mask_prompt: str | None = None,
    mask_cache_dir: str | None = None,
    transform=None,
):
    mask_source, mask_mode, mask_prompt = resolve_mask_settings(
        mask_source,
        mask_mode,
        mask_prompt,
        use_bbox,
        dataset_name=dataset_name,
    )
    if mask_source == "sam3":
        return MaskedImageDataset(
            df,
            root=root,
            dataset_name=dataset_name,
            mask_mode=mask_mode or "mask",
            mask_prompt=mask_prompt or "",
            mask_cache_dir=mask_cache_dir,
            data_root=data_root,
            use_bbox=use_bbox,
            transform=transform,
        )

    if should_use_bbox(dataset_name, use_bbox):
        validate_bbox_coverage(df, canonical_dataset_name(dataset_name))
        return BBoxImageDataset(df, root=root, transform=transform)
    return ImageDataset(df, root=root, transform=transform)


def _apply_mask(img: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.array(img)
    if arr.ndim == 2:
        arr[~mask] = 0
    else:
        arr[~mask] = 0
    return Image.fromarray(arr, mode=img.mode)


def _crop_to_mask(img: Image.Image, mask: np.ndarray) -> Image.Image:
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Mask crop requested but mask is empty")
    left = int(xs.min())
    right = int(xs.max()) + 1
    top = int(ys.min())
    bottom = int(ys.max()) + 1
    if right <= left or bottom <= top:
        raise ValueError("Mask crop has invalid bounds")
    return img.crop((left, top, right, bottom))
