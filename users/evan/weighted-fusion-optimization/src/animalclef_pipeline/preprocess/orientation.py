from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL import Image

from ..config import OrientationCanonicalizationConfig, PreprocessingConfig

_ORIENTATION_ORDER = ("top", "right", "bottom", "left")
_UNKNOWN_ORIENTATION_LABELS = {"", "na", "n/a", "nan", "none", "null", "unknown"}


def normalize_orientation_label(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in _UNKNOWN_ORIENTATION_LABELS:
        return None
    return text


def rotation_degrees_for_orientation(
    label: str | None,
    *,
    canonical_target: str,
) -> int | None:
    label_norm = normalize_orientation_label(label)
    target_norm = normalize_orientation_label(canonical_target)
    if label_norm is None or target_norm is None:
        return None
    if label_norm not in _ORIENTATION_ORDER or target_norm not in _ORIENTATION_ORDER:
        return None
    label_idx = _ORIENTATION_ORDER.index(label_norm)
    target_idx = _ORIENTATION_ORDER.index(target_norm)
    return int(((label_idx - target_idx) % 4) * 90)


def rotate_pil_image_quarter_turns(image: Image.Image, degrees: int) -> Image.Image:
    deg = int(degrees) % 360
    if deg == 0:
        return image
    if deg == 90:
        return image.transpose(Image.Transpose.ROTATE_90)
    if deg == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    if deg == 270:
        return image.transpose(Image.Transpose.ROTATE_270)
    raise ValueError(f"Quarter-turn rotation expected, got degrees={degrees}")


def _row_value(row: Any, key: str) -> object:
    if hasattr(row, "get"):
        try:
            return row.get(key)
        except Exception:
            pass
    try:
        return row[key]
    except Exception:
        return getattr(row, key, None)


@dataclass(frozen=True)
class MetadataOrientationCanonicalizer:
    canonical_target: str = "top"
    fallback_mode: str = "passthrough"
    orientation_column: str = "orientation"

    def __call__(self, row: Any, image: Any):
        if not isinstance(image, Image.Image):
            return image

        label = normalize_orientation_label(_row_value(row, self.orientation_column))
        degrees = rotation_degrees_for_orientation(
            label,
            canonical_target=self.canonical_target,
        )
        if degrees is None:
            fallback = str(self.fallback_mode).strip().lower()
            if fallback == "passthrough":
                return image
            if fallback == "error":
                image_id = _row_value(row, "image_id")
                raise ValueError(
                    "Unsupported or missing orientation label "
                    f"{label!r} for image_id={image_id!r}"
                )
            raise ValueError(f"Unsupported fallback_mode={self.fallback_mode!r}")
        return rotate_pil_image_quarter_turns(image, degrees)


def orientation_enabled_for_dataset(
    cfg: OrientationCanonicalizationConfig,
    dataset_name: str,
) -> bool:
    if not bool(cfg.enabled):
        return False
    dataset_key = str(dataset_name).strip().lower()
    allowed = {str(x).strip().lower() for x in cfg.datasets}
    return dataset_key in allowed


def build_orientation_row_transform(
    cfg: PreprocessingConfig,
    dataset_name: str,
    *,
    apply_to: str,
):
    orientation_cfg = cfg.orientation
    if not orientation_enabled_for_dataset(orientation_cfg, dataset_name):
        return None

    apply_key = str(apply_to).strip().lower()
    if apply_key == "global" and not bool(orientation_cfg.apply_to_global):
        return None
    if apply_key == "local" and not bool(orientation_cfg.apply_to_local):
        return None
    if apply_key not in {"global", "local"}:
        raise ValueError(f"Unsupported apply_to={apply_to!r}. Use 'global' or 'local'.")

    strategy = str(orientation_cfg.strategy).strip().lower()
    if strategy != "metadata_label_rotation":
        raise ValueError(
            "Unsupported preprocessing.orientation.strategy="
            f"{orientation_cfg.strategy!r}"
        )
    return MetadataOrientationCanonicalizer(
        canonical_target=str(orientation_cfg.canonical_target).strip().lower(),
        fallback_mode=str(orientation_cfg.fallback_mode).strip().lower(),
    )


def describe_orientation_canonicalization(
    cfg: PreprocessingConfig,
    dataset_name: str,
) -> dict[str, object]:
    orientation_cfg = cfg.orientation
    active = orientation_enabled_for_dataset(orientation_cfg, dataset_name)
    return {
        "enabled": bool(orientation_cfg.enabled),
        "active_for_dataset": bool(active),
        "datasets": [str(x) for x in orientation_cfg.datasets],
        "strategy": str(orientation_cfg.strategy),
        "canonical_target": str(orientation_cfg.canonical_target),
        "apply_to_global": bool(orientation_cfg.apply_to_global),
        "apply_to_local": bool(orientation_cfg.apply_to_local),
        "fallback_mode": str(orientation_cfg.fallback_mode),
    }


__all__ = [
    "MetadataOrientationCanonicalizer",
    "build_orientation_row_transform",
    "describe_orientation_canonicalization",
    "normalize_orientation_label",
    "orientation_enabled_for_dataset",
    "rotate_pil_image_quarter_turns",
    "rotation_degrees_for_orientation",
]
