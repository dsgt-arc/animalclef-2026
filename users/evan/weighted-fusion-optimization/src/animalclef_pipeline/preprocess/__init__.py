from __future__ import annotations

from collections.abc import Callable

from ..config import PreprocessingConfig
from .crop import CropBlackBorders
from .orientation import (
    build_orientation_row_transform,
    describe_orientation_canonicalization,
)
from .views import compose_image_transforms, generate_views, transform_uses_cuda


_SEGMENT_MASKED_ALIASES = {
    "masked_rgb",
    "seg_masked_rgb",
    "yolo_masked_rgb",
    "sam3_masked_rgb",
}
_SEGMENT_MASKED_SQUARE_PAD_ALIASES = {
    "masked_rgb_square_pad",
    "seg_masked_rgb_square_pad",
    "yolo_masked_rgb_square_pad",
    "sam3_masked_rgb_square_pad",
}
_SEGMENT_MASKED_SQUARE_PAD_FULLFRAME_ALIASES = {
    "masked_rgb_square_pad_fullframe",
    "seg_masked_rgb_square_pad_fullframe",
    "yolo_masked_rgb_square_pad_fullframe",
    "sam3_masked_rgb_square_pad_fullframe",
}
_SEGMENT_CROP_ALIASES = {
    "mask_crop",
    "seg_mask_crop",
    "yolo_mask_crop",
    "sam3_mask_crop",
}
_SEGMENT_CROP_SQUARE_PAD_ALIASES = {
    "mask_crop_square_pad",
    "seg_mask_crop_square_pad",
    "yolo_mask_crop_square_pad",
    "sam3_mask_crop_square_pad",
}
_SEGMENT_ALL_ALIASES = _SEGMENT_MASKED_ALIASES | _SEGMENT_CROP_ALIASES


def build_segment_pre_transform(*args, **kwargs):
    from .segment import build_segment_pre_transform as _build_segment_pre_transform

    return _build_segment_pre_transform(*args, **kwargs)


def _normalize_mode_for_dataset(mode: str, dataset_name: str) -> str:
    _ = dataset_name
    return str(mode).strip().lower()


def resolve_preprocess_mode(cfg: PreprocessingConfig, dataset_name: str) -> str:
    mode = cfg.dataset_modes.get(dataset_name, cfg.default_mode)
    return _normalize_mode_for_dataset(str(mode), dataset_name)


def resolve_segmentation_backend_for_mode(cfg: PreprocessingConfig, mode: str) -> str | None:
    mode_norm = str(mode).strip().lower()
    if mode_norm in {"", "none", "off", "crop_black"}:
        return None

    if mode_norm in {"sam3_masked_rgb", "sam3_mask_crop"}:
        return "sam3"
    if mode_norm in {"yolo_masked_rgb", "yolo_mask_crop"}:
        return "yolo"
    if mode_norm in {"sam3_masked_rgb_square_pad"}:
        return "sam3"
    if mode_norm in {"yolo_masked_rgb_square_pad"}:
        return "yolo"
    if mode_norm in {"sam3_masked_rgb_square_pad_fullframe"}:
        return "sam3"
    if mode_norm in {"yolo_masked_rgb_square_pad_fullframe"}:
        return "yolo"
    if mode_norm in {"sam3_mask_crop_square_pad"}:
        return "sam3"
    if mode_norm in {"yolo_mask_crop_square_pad"}:
        return "yolo"

    if mode_norm in (
        _SEGMENT_ALL_ALIASES
        | _SEGMENT_MASKED_SQUARE_PAD_ALIASES
        | _SEGMENT_MASKED_SQUARE_PAD_FULLFRAME_ALIASES
        | _SEGMENT_CROP_SQUARE_PAD_ALIASES
    ):
        backend = str(cfg.seg_backend).strip().lower()
        if backend in {"sam3", "sam"}:
            return "sam3"
        if backend in {"yolo", "ultralytics"}:
            return "yolo"
        return backend or None

    return None


def build_pre_transform_for_mode(
    cfg: PreprocessingConfig,
    mode: str,
    runtime_device: str | None = None,
    dataset_name: str | None = None,
) -> Callable | None:
    mode_norm = str(mode).strip().lower()
    if mode_norm in {"", "none", "off"}:
        return None
    if mode_norm == "crop_black":
        return CropBlackBorders(
            threshold=cfg.black_threshold,
            padding=cfg.black_padding,
        )
    if mode_norm in {"masked_rgb", "seg_masked_rgb", "yolo_masked_rgb", "sam3_masked_rgb"}:
        backend_override = None
        if mode_norm == "yolo_masked_rgb":
            backend_override = "yolo"
        elif mode_norm == "sam3_masked_rgb":
            backend_override = "sam3"
        return build_segment_pre_transform(
            enabled=True,
            cfg=cfg,
            variant="masked_rgb",
            runtime_device=runtime_device,
            backend_override=backend_override,
            dataset_name=dataset_name,
        )
    if mode_norm in {
        "masked_rgb_square_pad",
        "seg_masked_rgb_square_pad",
        "yolo_masked_rgb_square_pad",
        "sam3_masked_rgb_square_pad",
    }:
        backend_override = None
        if mode_norm == "yolo_masked_rgb_square_pad":
            backend_override = "yolo"
        elif mode_norm == "sam3_masked_rgb_square_pad":
            backend_override = "sam3"
        return build_segment_pre_transform(
            enabled=True,
            cfg=cfg,
            variant="masked_rgb",
            runtime_device=runtime_device,
            backend_override=backend_override,
            square_pad=True,
            dataset_name=dataset_name,
        )
    if mode_norm in {
        "masked_rgb_square_pad_fullframe",
        "seg_masked_rgb_square_pad_fullframe",
        "yolo_masked_rgb_square_pad_fullframe",
        "sam3_masked_rgb_square_pad_fullframe",
    }:
        backend_override = None
        if mode_norm == "yolo_masked_rgb_square_pad_fullframe":
            backend_override = "yolo"
        elif mode_norm == "sam3_masked_rgb_square_pad_fullframe":
            backend_override = "sam3"
        return build_segment_pre_transform(
            enabled=True,
            cfg=cfg,
            variant="masked_rgb",
            runtime_device=runtime_device,
            backend_override=backend_override,
            square_pad=True,
            crop_before_square_pad=False,
            dataset_name=dataset_name,
        )
    if mode_norm in {"mask_crop", "seg_mask_crop", "yolo_mask_crop", "sam3_mask_crop"}:
        backend_override = None
        if mode_norm == "yolo_mask_crop":
            backend_override = "yolo"
        elif mode_norm == "sam3_mask_crop":
            backend_override = "sam3"
        return build_segment_pre_transform(
            enabled=True,
            cfg=cfg,
            variant="mask_crop",
            runtime_device=runtime_device,
            backend_override=backend_override,
            dataset_name=dataset_name,
        )
    if mode_norm in {
        "mask_crop_square_pad",
        "seg_mask_crop_square_pad",
        "yolo_mask_crop_square_pad",
        "sam3_mask_crop_square_pad",
    }:
        backend_override = None
        if mode_norm == "yolo_mask_crop_square_pad":
            backend_override = "yolo"
        elif mode_norm == "sam3_mask_crop_square_pad":
            backend_override = "sam3"
        return build_segment_pre_transform(
            enabled=True,
            cfg=cfg,
            variant="mask_crop",
            runtime_device=runtime_device,
            backend_override=backend_override,
            square_pad=True,
            dataset_name=dataset_name,
        )
    raise ValueError(
        f"Unsupported preprocessing mode '{mode_norm}'. "
        "Supported modes: none, crop_black, masked_rgb, masked_rgb_square_pad, mask_crop, "
        "mask_crop_square_pad, masked_rgb_square_pad_fullframe, sam3_masked_rgb, "
        "sam3_masked_rgb_square_pad, sam3_masked_rgb_square_pad_fullframe, "
        "sam3_mask_crop, sam3_mask_crop_square_pad"
    )


def build_dataset_pre_transform(
    cfg: PreprocessingConfig,
    dataset_name: str,
    runtime_device: str | None = None,
) -> Callable | None:
    mode = resolve_preprocess_mode(cfg, dataset_name)
    try:
        return build_pre_transform_for_mode(
            cfg,
            mode,
            runtime_device=runtime_device,
            dataset_name=dataset_name,
        )
    except ValueError as exc:
        raise ValueError(
            f"Unsupported preprocessing mode '{mode}' for dataset '{dataset_name}'. "
            "Supported modes: none, crop_black, masked_rgb, masked_rgb_square_pad, mask_crop, "
            "mask_crop_square_pad, masked_rgb_square_pad_fullframe, sam3_masked_rgb, "
            "sam3_masked_rgb_square_pad, sam3_masked_rgb_square_pad_fullframe, "
            "sam3_mask_crop, sam3_mask_crop_square_pad"
        ) from exc


__all__ = [
    "CropBlackBorders",
    "build_pre_transform_for_mode",
    "build_orientation_row_transform",
    "build_dataset_pre_transform",
    "build_segment_pre_transform",
    "compose_image_transforms",
    "describe_orientation_canonicalization",
    "generate_views",
    "resolve_preprocess_mode",
    "resolve_segmentation_backend_for_mode",
    "transform_uses_cuda",
]
