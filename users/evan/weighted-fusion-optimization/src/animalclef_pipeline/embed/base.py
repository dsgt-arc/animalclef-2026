from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from functools import partial

import torchvision.transforms as T
import torchvision.transforms.functional as TF


def _resize_long_edge_keep_aspect(image, image_size: int):
    _, h, w = TF.get_dimensions(image)
    current_long = max(int(h), int(w))
    if current_long == int(image_size):
        return image

    scale = float(image_size) / float(current_long)
    new_h = max(1, int(round(float(h) * scale)))
    new_w = max(1, int(round(float(w) * scale)))
    return TF.resize(image, [new_h, new_w], antialias=True)


def _resize_and_pad_square_keep_aspect(image, image_size: int, fill: int = 0):
    resized = _resize_long_edge_keep_aspect(image, image_size=int(image_size))
    _, h, w = TF.get_dimensions(resized)
    pad_h = max(0, int(image_size) - int(h))
    pad_w = max(0, int(image_size) - int(w))
    if pad_h == 0 and pad_w == 0:
        return resized
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    return TF.pad(resized, [left, top, right, bottom], fill=int(fill))


def build_square_resize_transform(image_size: int, resize_mode: str = "stretch", pad_fill: int = 0) -> Callable:
    mode = str(resize_mode).strip().lower()
    if mode in {"stretch", "resize", "square"}:
        return T.Resize((int(image_size), int(image_size)))
    if mode in {"pad", "letterbox", "keep_aspect"}:
        return T.Lambda(
            partial(
                _resize_and_pad_square_keep_aspect,
                image_size=int(image_size),
                fill=int(pad_fill),
            )
        )
    raise ValueError(
        f"Unsupported global resize_mode='{resize_mode}'. "
        "Use one of: stretch, pad."
    )


def normalize_model_key(name: str | None) -> str:
    if not name:
        return ""
    return str(name).strip().lower()


def build_normalized_rgb_transform(
    image_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    hflip: bool = False,
    vflip: bool = False,
    resize_mode: str = "stretch",
    pad_fill: int = 0,
) -> T.Compose:
    steps: list[object] = [
        build_square_resize_transform(
            image_size=int(image_size),
            resize_mode=resize_mode,
            pad_fill=int(pad_fill),
        )
    ]
    if hflip:
        steps.append(T.RandomHorizontalFlip(p=1.0))
    if vflip:
        steps.append(T.RandomVerticalFlip(p=1.0))
    steps.extend([T.ToTensor(), T.Normalize(mean=mean, std=std)])
    return T.Compose(steps)
