from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageOps
import torchvision.transforms as T

from .config import PreprocessingConfig


class CropBlackBorders:
    """Crop outer black borders while preserving the original subject region."""

    def __init__(self, threshold: int = 8, padding: int = 0):
        self.threshold = int(max(0, threshold))
        self.padding = int(max(0, padding))

    def _pad_square(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img

        side = max(w, h)
        pad_left = (side - w) // 2
        pad_right = side - w - pad_left
        pad_top = (side - h) // 2
        pad_bottom = side - h - pad_top
        return ImageOps.expand(
            img,
            border=(pad_left, pad_top, pad_right, pad_bottom),
            fill=0,
        )

    def __call__(self, img: Image.Image) -> Image.Image:
        if not isinstance(img, Image.Image):
            return img

        arr = np.asarray(img)
        if arr.ndim == 2:
            mask = arr > self.threshold
        else:
            mask = np.any(arr > self.threshold, axis=-1)

        cropped = img
        if np.any(mask):
            ys, xs = np.where(mask)
            y0 = max(0, int(ys.min()) - self.padding)
            y1 = min(arr.shape[0] - 1, int(ys.max()) + self.padding)
            x0 = max(0, int(xs.min()) - self.padding)
            x1 = min(arr.shape[1] - 1, int(xs.max()) + self.padding)
            if not (
                y0 == 0
                and y1 == arr.shape[0] - 1
                and x0 == 0
                and x1 == arr.shape[1] - 1
            ):
                cropped = img.crop((x0, y0, x1 + 1, y1 + 1))

        return self._pad_square(cropped)


def resolve_preprocess_mode(cfg: PreprocessingConfig, dataset_name: str) -> str:
    mode = cfg.dataset_modes.get(dataset_name, cfg.default_mode)
    return str(mode).strip().lower()


def build_dataset_pre_transform(cfg: PreprocessingConfig, dataset_name: str) -> Callable | None:
    mode = resolve_preprocess_mode(cfg, dataset_name)
    if mode in {"", "none", "off"}:
        return None
    if mode == "crop_black":
        return CropBlackBorders(
            threshold=cfg.black_threshold,
            padding=cfg.black_padding,
        )
    raise ValueError(
        f"Unsupported preprocessing mode '{mode}' for dataset '{dataset_name}'. "
        "Supported modes: none, crop_black"
    )


def compose_image_transforms(pre_transform: Callable | None, base_transform: Callable | None) -> Callable | None:
    if pre_transform is None:
        return base_transform
    if base_transform is None:
        return pre_transform

    if isinstance(base_transform, T.Compose):
        return T.Compose([pre_transform, *base_transform.transforms])
    return T.Compose([pre_transform, base_transform])
