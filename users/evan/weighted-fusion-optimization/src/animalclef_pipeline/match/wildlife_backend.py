from __future__ import annotations

from collections.abc import Mapping
from functools import partial
import os
import time
from typing import Any, Callable

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

from ..config import LocalConfig
from ..data import make_image_dataset
from ..logging import log as _log
from ..preprocess import compose_image_transforms, transform_uses_cuda
from .features import normalize_similarity_output
from .lightglue import build_wildlife_counts_collector, build_wildlife_lightglue_matcher
from .loftr import build_wildlife_loftr_matcher


def _is_empty_ransac_model_error(exc: Exception) -> bool:
    msg = str(exc)
    return "setModelParameters" in msg and "!model.empty()" in msg


def _resize_long_edge_keep_aspect(image: Any, long_edge: int) -> Any:
    if long_edge <= 0:
        raise ValueError(f"local_resize_long_edge must be > 0, got {long_edge}")

    _, h, w = TF.get_dimensions(image)
    current_long = max(int(h), int(w))
    if current_long == long_edge:
        return image

    scale = float(long_edge) / float(current_long)
    new_h = max(1, int(round(float(h) * scale)))
    new_w = max(1, int(round(float(w) * scale)))
    return TF.resize(image, [new_h, new_w], antialias=True)


def _resize_and_pad_square_keep_aspect(image: Any, long_edge: int) -> Any:
    resized = _resize_long_edge_keep_aspect(image, long_edge=long_edge)
    _, h, w = TF.get_dimensions(resized)
    pad_h = max(0, int(long_edge) - int(h))
    pad_w = max(0, int(long_edge) - int(w))
    if pad_h == 0 and pad_w == 0:
        return resized
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    return TF.pad(resized, [left, top, right, bottom], fill=0)


def _resize_mask_u8(mask_u8: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = int(hw[0]), int(hw[1])
    mask = np.where(np.asarray(mask_u8, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
    if mask.shape == (h, w):
        return mask
    resized = TF.resize(
        Image.fromarray(mask),
        [h, w],
        interpolation=T.InterpolationMode.NEAREST,
    )
    return np.asarray(resized, dtype=np.uint8)


def _apply_fullres_mask_to_image(image: Image.Image, mask_u8: np.ndarray) -> Image.Image:
    rgb = np.asarray(image, dtype=np.uint8)
    mask = _resize_mask_u8(mask_u8, (int(rgb.shape[0]), int(rgb.shape[1])))
    masked = rgb * (mask > 0)[..., None]
    return Image.fromarray(masked.astype(np.uint8), mode="RGB")


class _PreMaskedImageDataset:
    def __init__(self, base_dataset: Any, masks_fullres: list[np.ndarray]):
        if len(masks_fullres) != len(base_dataset):
            raise RuntimeError(
                "spot_local_masks_fullres length mismatch: "
                f"{len(masks_fullres)} != {len(base_dataset)}"
            )
        self._base_dataset = base_dataset
        self._masks_fullres = [np.asarray(mask, dtype=np.uint8) for mask in masks_fullres]

    def __len__(self) -> int:
        return len(self._base_dataset)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_dataset, name)

    @property
    def transform(self) -> Any:
        return getattr(self._base_dataset, "transform", None)

    @transform.setter
    def transform(self, value: Any) -> None:
        setattr(self._base_dataset, "transform", value)

    def __getitem__(self, idx: int):
        if hasattr(self._base_dataset, "get_row_image"):
            image = self._base_dataset.get_row_image(idx)
        else:
            data = self.metadata.iloc[idx]
            if self.root:
                img_path = os.path.join(self.root, data[self.col_path])
            else:
                img_path = data[self.col_path]
            image = self._base_dataset.get_image(img_path)
        image = _apply_fullres_mask_to_image(image, self._masks_fullres[idx])

        if self.transform:
            image = self.transform(image)

        if self.load_label:
            return image, self.labels[idx]
        return image


def _run_with_safe_extractor_workers(
    extractor: Any,
    *,
    transform: object | None,
    context: str,
    fn: Callable[[], Any],
) -> Any:
    requested_workers = getattr(extractor, "num_workers", None)
    if requested_workers is None or not transform_uses_cuda(transform):
        return fn()

    try:
        requested_workers_int = int(requested_workers)
    except (TypeError, ValueError):
        return fn()
    if requested_workers_int <= 0:
        return fn()

    _log(
        f"{context}: forcing extractor.num_workers=0 because preprocessing transform uses CUDA "
        "and DataLoader workers cannot safely initialize CUDA after fork."
    )
    setattr(extractor, "num_workers", 0)
    try:
        return fn()
    finally:
        setattr(extractor, "num_workers", requested_workers)


def _axis_take(arr, keep: np.ndarray):
    if arr is None:
        return arr
    if not hasattr(arr, "shape"):
        return arr
    shp = tuple(int(x) for x in arr.shape)
    if len(shp) >= 1 and shp[0] == len(keep):
        if isinstance(arr, torch.Tensor):
            idx = torch.from_numpy(np.where(keep)[0]).to(arr.device)
            return arr.index_select(0, idx)
        return arr[keep]
    if len(shp) >= 2 and shp[1] == len(keep):
        if isinstance(arr, torch.Tensor):
            idx = torch.from_numpy(np.where(keep)[0]).to(arr.device)
            return arr.index_select(1, idx)
        return arr[:, keep]
    return arr


def filter_local_features_by_mask(feature: dict, mask_sq_u8: np.ndarray) -> dict:
    out = dict(feature)
    kpts = out.get("keypoints")
    if kpts is None:
        return out
    if isinstance(kpts, torch.Tensor):
        k_np = kpts.detach().cpu().numpy()
    else:
        k_np = np.asarray(kpts)
    if k_np.ndim != 2 or k_np.shape[1] < 2:
        return out
    h, w = int(mask_sq_u8.shape[0]), int(mask_sq_u8.shape[1])
    x = np.rint(k_np[:, 0]).astype(np.int64)
    y = np.rint(k_np[:, 1]).astype(np.int64)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    keep = np.zeros((len(x),), dtype=bool)
    keep[valid] = mask_sq_u8[y[valid], x[valid]] > 0
    for key in ["keypoints", "descriptors", "keypoint_scores", "oris", "scales"]:
        if key in out:
            out[key] = _axis_take(out[key], keep)
    return out


def _feature_count(feature: Any) -> int | None:
    if isinstance(feature, torch.Tensor):
        return None

    if isinstance(feature, Mapping):
        kpts = feature.get("keypoints")
    else:
        getter = getattr(feature, "get", None)
        if not callable(getter):
            return None
        kpts = getter("keypoints")

    if kpts is None:
        return 0
    if isinstance(kpts, torch.Tensor):
        return int(kpts.shape[0]) if kpts.ndim >= 1 else 0
    arr = np.asarray(kpts)
    return int(arr.shape[0]) if arr.ndim >= 1 else 0


def _feature_counts_or_none(features: list[Any]) -> np.ndarray | None:
    counts: list[int] = []
    for feature in features:
        count = _feature_count(feature)
        if count is None:
            return None
        counts.append(int(count))
    return np.asarray(counts, dtype=np.int32)


def _ratio_normalize_similarity_output(
    normalized: np.ndarray | dict[str, np.ndarray],
    *,
    feature_counts: np.ndarray,
    pairs: list[tuple[int, int]],
) -> np.ndarray | dict[str, np.ndarray]:
    def _apply(mat: np.ndarray) -> np.ndarray:
        out = np.asarray(mat, dtype=np.float32).copy()
        for i, j in pairs:
            if not np.isfinite(out[i, j]):
                continue
            denom = min(int(feature_counts[i]), int(feature_counts[j]))
            score = 0.0 if denom <= 0 else float(out[i, j]) / float(denom)
            out[i, j] = score
            out[j, i] = score
        np.fill_diagonal(out, 0.0)
        return out

    if isinstance(normalized, dict):
        out: dict[str, np.ndarray] = {}
        for key, mat in normalized.items():
            out[key] = _apply(mat) if str(key).startswith("t") else np.asarray(mat, dtype=np.float32).copy()
        return out
    return _apply(normalized)


def build_wildlife_tools_channels(cfg: LocalConfig, device: str) -> dict[str, Callable[..., Any]]:
    from wildlife_tools.features import AlikedExtractor, DiskExtractor, SiftExtractor, SuperPointExtractor
    from wildlife_tools.features.memory import DataToMemory
    from wildlife_tools.similarity import SimilarityPipeline

    channels: dict[str, Callable[..., Any]] = {}
    extractor_num_workers = max(0, int(cfg.pair_num_workers))
    # Preserve aspect ratio and letterbox-pad to fixed square size for stable collation.
    local_transform = T.Compose(
        [
            T.Lambda(partial(_resize_and_pad_square_keep_aspect, long_edge=cfg.local_resize_long_edge)),
            T.ToTensor(),
        ]
    )

    collector = build_wildlife_counts_collector(
        cfg.count_thresholds,
        confidence_features=cfg.confidence_features,
    )

    def make_lg(features: str) -> Any:
        return build_wildlife_lightglue_matcher(
            features=features,
            device=device,
            batch_size=cfg.pair_batch_size,
            num_workers=cfg.pair_num_workers,
            count_thresholds=cfg.count_thresholds,
            confidence_features=cfg.confidence_features,
            init_threshold=0.1,
            collector=collector,
        )

    requested = set(cfg.wildlife_tools_channels)

    def configure_extractor_workers(extractor: Any) -> Any:
        # wildlife-tools local extractors spawn their own DataLoader workers.
        # Keep that aligned with our configured pair worker budget.
        if hasattr(extractor, "num_workers"):
            extractor.num_workers = extractor_num_workers
        return extractor

    if "wt_superpoint_lg" in requested:
        channels["wt_superpoint_lg"] = SimilarityPipeline(
            extractor=configure_extractor_workers(
                SuperPointExtractor(max_num_keypoints=cfg.local_max_kp, device=device)
            ),
            matcher=make_lg("superpoint"),
            calibration=None,
            transform=local_transform,
        )

    if "wt_aliked_lg" in requested:
        channels["wt_aliked_lg"] = SimilarityPipeline(
            extractor=configure_extractor_workers(
                AlikedExtractor(max_num_keypoints=cfg.local_max_kp, device=device)
            ),
            matcher=make_lg("aliked"),
            calibration=None,
            transform=local_transform,
        )

    if "wt_disk_lg" in requested:
        channels["wt_disk_lg"] = SimilarityPipeline(
            extractor=configure_extractor_workers(
                DiskExtractor(max_num_keypoints=cfg.local_max_kp, device=device)
            ),
            matcher=make_lg("disk"),
            calibration=None,
            transform=local_transform,
        )

    if "wt_sift_lg" in requested:
        channels["wt_sift_lg"] = SimilarityPipeline(
            extractor=configure_extractor_workers(
                SiftExtractor(max_num_keypoints=cfg.local_max_kp, device=device)
            ),
            matcher=make_lg("sift"),
            calibration=None,
            transform=local_transform,
        )

    if cfg.enable_loftr or "wt_loftr" in requested:
        channels["wt_loftr"] = SimilarityPipeline(
            extractor=DataToMemory(),
            matcher=build_wildlife_loftr_matcher(
                device=device,
                batch_size=cfg.pair_batch_size,
                num_workers=cfg.pair_num_workers,
                count_thresholds=cfg.count_thresholds,
                confidence_features=cfg.confidence_features,
                pretrained="outdoor",
                init_threshold=0.2,
                apply_fine=False,
                collector=collector,
            ),
            calibration=None,
            transform=T.Compose(
                [
                    T.Resize((192, 192)),
                    T.Grayscale(num_output_channels=1),
                    T.ToTensor(),
                ]
            ),
        )

    return channels


def compute_wildlife_tools_matrices(
    channels: dict[str, Callable[..., Any]],
    meta_df,
    root: str,
    pairs: list[tuple[int, int]],
    pre_transform: object | None = None,
    row_transform: object | None = None,
    *,
    spot_local_masks_fullres: list[np.ndarray] | None = None,
    score_mode: str = "matches",
    spot_local_masks_square: list[np.ndarray] | None = None,
    spot_channel_names: set[str] | None = None,
) -> dict[str, np.ndarray]:
    from wildlife_tools.data import FeatureDataset

    if not channels:
        return {}

    ds = make_image_dataset(
        meta_df,
        root=root,
        transform=None,
        load_label=True,
        row_transform=row_transform,
    )
    masked_ds = None
    if spot_local_masks_fullres is not None:
        masked_ds = _PreMaskedImageDataset(ds, spot_local_masks_fullres)
    out: dict[str, np.ndarray] = {}
    spot_names = set(spot_channel_names or set())
    score_mode_key = str(score_mode).strip().lower()

    def _extract_feature_dataset(
        name: str,
        pipe_fn,
        *,
        image_ds: Any,
        masks_sq: list[np.ndarray] | None = None,
    ):
        extractor = getattr(pipe_fn, "extractor", None)
        matcher = getattr(pipe_fn, "matcher", None)
        if extractor is None or matcher is None:
            raise RuntimeError(
                f"Channel '{name}' does not expose extractor/matcher for explicit local scoring."
            )
        if masks_sq is not None and len(masks_sq) != len(image_ds):
            raise RuntimeError(
                f"spot_local_masks_square length mismatch for '{name}': "
                f"{len(masks_sq)} != {len(image_ds)}"
            )

        original_ds_transform = getattr(image_ds, "transform", None)
        image_ds.transform = pipe_fn.transform
        try:
            feat_ds = _run_with_safe_extractor_workers(
                extractor,
                transform=pipe_fn.transform,
                context=f"wildlife-tools channel '{name}'",
                fn=lambda: extractor(image_ds),
            )
        finally:
            image_ds.transform = original_ds_transform
        raw_feats = getattr(feat_ds, "features", None)
        if raw_feats is None:
            raise RuntimeError(f"Extractor output for '{name}' does not provide .features")

        if masks_sq is not None:
            filtered_feats = [
                filter_local_features_by_mask(feat, masks_sq[i])
                for i, feat in enumerate(raw_feats)
            ]
        else:
            filtered_feats = list(raw_feats)
        feature_ds = FeatureDataset(
            features=filtered_feats,
            metadata=meta_df,
            col_label="identity",
            load_label=True,
        )
        feature_counts = _feature_counts_or_none(filtered_feats)
        return feature_ds, matcher, feature_counts

    def _run_matcher_on_feature_dataset(
        name: str,
        matcher: Any,
        feature_ds: Any,
        pairs_in: list[tuple[int, int]],
        *,
        force_batch_size_one: bool,
    ):
        original_batch_size = getattr(matcher, "batch_size", None)
        forced_bs = False
        if force_batch_size_one and original_batch_size is not None:
            try:
                if int(original_batch_size) != 1:
                    setattr(matcher, "batch_size", 1)
                    forced_bs = True
            except Exception:
                forced_bs = False
        if forced_bs:
            _log(
                f"wildlife-tools explicit-score channel '{name}': forcing matcher batch_size=1 "
                "for variable-length keypoint tensors."
            )
        try:
            return matcher(feature_ds, feature_ds, pairs=pairs_in)
        finally:
            if forced_bs:
                try:
                    setattr(matcher, "batch_size", original_batch_size)
                except Exception:
                    pass

    def _run_explicit_feature_channel(
        name: str,
        pipe_fn,
        pairs_in: list[tuple[int, int]],
        *,
        image_ds: Any,
        masks_sq: list[np.ndarray] | None = None,
    ):
        feature_ds, matcher, feature_counts = _extract_feature_dataset(
            name,
            pipe_fn,
            image_ds=image_ds,
            masks_sq=masks_sq,
        )
        raw = _run_matcher_on_feature_dataset(
            name,
            matcher,
            feature_ds,
            pairs_in,
            force_batch_size_one=feature_counts is not None,
        )
        normalized = normalize_similarity_output(raw)
        if score_mode_key == "match_ratio":
            if feature_counts is None:
                _log(
                    f"wildlife-tools explicit-score channel '{name}': match_ratio is unavailable for "
                    "tensor-backed detector-free features; falling back to raw match counts."
                )
            else:
                normalized = _ratio_normalize_similarity_output(
                    normalized,
                    feature_counts=feature_counts,
                    pairs=pairs_in,
                )
        return normalized

    for name, pipe_fn in channels.items():
        base_transform = getattr(pipe_fn, "_base_transform", None)
        if base_transform is None:
            base_transform = getattr(pipe_fn, "transform", None)
            setattr(pipe_fn, "_base_transform", base_transform)
        pipe_fn.transform = compose_image_transforms(pre_transform, base_transform)

        _log(f"wildlife-tools channel start: {name} (pairs={len(pairs)})")
        t0 = time.perf_counter()
        try:
            if name in spot_names:
                if masked_ds is None:
                    raise RuntimeError(
                        f"spot_local_masks_fullres is required for spot channel '{name}'"
                    )
                normalized = _run_explicit_feature_channel(
                    name,
                    pipe_fn,
                    pairs,
                    image_ds=masked_ds,
                    masks_sq=spot_local_masks_square,
                )
            elif score_mode_key == "match_ratio":
                normalized = _run_explicit_feature_channel(
                    name,
                    pipe_fn,
                    pairs,
                    image_ds=ds,
                )
            else:
                extractor = getattr(pipe_fn, "extractor", None)
                if extractor is None:
                    raw = pipe_fn(ds, ds, pairs=pairs)
                else:
                    raw = _run_with_safe_extractor_workers(
                        extractor,
                        transform=pipe_fn.transform,
                        context=f"wildlife-tools channel '{name}'",
                        fn=lambda: pipe_fn(ds, ds, pairs=pairs),
                    )
                normalized = normalize_similarity_output(raw)
        except Exception as exc:
            if _is_empty_ransac_model_error(exc):
                _log(f"Skipping {name}: OpenCV RANSAC returned an empty model for this dataset split.")
                continue
            raise
        if isinstance(normalized, dict):
            for suffix, mat in normalized.items():
                out[f"{name}_{suffix}"] = mat
            _log(
                f"wildlife-tools channel done: {name} -> "
                f"{list(normalized.keys())} ({time.perf_counter() - t0:.1f}s)"
            )
        else:
            out[name] = normalized
            _log(f"wildlife-tools channel done: {name} ({time.perf_counter() - t0:.1f}s)")
    return out


__all__ = [
    "_resize_long_edge_keep_aspect",
    "_resize_and_pad_square_keep_aspect",
    "build_wildlife_tools_channels",
    "compute_wildlife_tools_matrices",
]
