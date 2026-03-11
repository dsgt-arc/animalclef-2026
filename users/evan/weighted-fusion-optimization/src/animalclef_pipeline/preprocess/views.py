from __future__ import annotations

from collections.abc import Callable, Sequence

import torchvision.transforms as T


def compose_image_transforms(pre_transform: Callable | None, base_transform: Callable | None) -> Callable | None:
    if pre_transform is None:
        return base_transform
    if base_transform is None:
        return pre_transform

    if isinstance(base_transform, T.Compose):
        return T.Compose([pre_transform, *base_transform.transforms])
    return T.Compose([pre_transform, base_transform])


def generate_views(image, view_transforms: Sequence[Callable] | None):
    """Generate multiple views from an image; empty/None returns the original image as a single view."""
    if not view_transforms:
        return [image]
    return [view(image) for view in view_transforms]


def _iter_transform_chain(transform: Callable | None):
    if transform is None:
        return
    if isinstance(transform, T.Compose):
        for child in transform.transforms:
            yield from _iter_transform_chain(child)
        return

    nested = getattr(transform, "transforms", None)
    if isinstance(nested, (list, tuple)):
        for child in nested:
            yield from _iter_transform_chain(child)
        return

    yield transform


def _device_looks_like_cuda(device: object) -> bool:
    text = str(device).strip().lower()
    if not text:
        return False
    return text == "cuda" or text.startswith("cuda:") or text.isdigit()


def transform_uses_cuda(transform: Callable | None) -> bool:
    for child in _iter_transform_chain(transform):
        if _device_looks_like_cuda(getattr(child, "device", "")):
            return True
    return False
