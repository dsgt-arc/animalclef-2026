from __future__ import annotations

from functools import partial
import time
from datetime import datetime
from typing import Any, Callable

import numpy as np
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from .config import LocalConfig
from .data import make_image_dataset
from .preprocess import compose_image_transforms


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def _normalize_output(raw: Any) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        return raw.astype(np.float32)

    if isinstance(raw, dict):
        if "score" in raw and isinstance(raw["score"], np.ndarray):
            return raw["score"].astype(np.float32)

        numeric_keys = [k for k in raw if isinstance(k, (float, int))]
        if numeric_keys:
            mats = [np.asarray(raw[k], dtype=np.float32) for k in sorted(numeric_keys)]
            return np.mean(np.stack(mats, axis=0), axis=0).astype(np.float32)

    return np.asarray(raw, dtype=np.float32)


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


def build_wildlife_tools_channels(cfg: LocalConfig, device: str) -> dict[str, Callable[..., Any]]:
    from wildlife_tools.features import AlikedExtractor, DiskExtractor, SiftExtractor, SuperPointExtractor
    from wildlife_tools.features.memory import DataToMemory
    from wildlife_tools.similarity import CollectCounts, MatchLOFTR, MatchLightGlue, SimilarityPipeline

    channels: dict[str, Callable[..., Any]] = {}
    # Preserve aspect ratio and letterbox-pad to fixed square size for stable collation.
    local_transform = T.Compose(
        [
            T.Lambda(partial(_resize_and_pad_square_keep_aspect, long_edge=cfg.local_resize_long_edge)),
            T.ToTensor(),
        ]
    )

    collector = CollectCounts(thresholds=tuple(cfg.count_thresholds))

    def make_lg(features: str) -> MatchLightGlue:
        return MatchLightGlue(
            features=features,
            init_threshold=0.1,
            batch_size=cfg.pair_batch_size,
            num_workers=cfg.pair_num_workers,
            collector=collector,
            tqdm_silent=False,
            device=device,
        )

    requested = set(cfg.wildlife_tools_channels)

    if "wt_superpoint_lg" in requested:
        channels["wt_superpoint_lg"] = SimilarityPipeline(
            extractor=SuperPointExtractor(max_num_keypoints=cfg.local_max_kp, device=device),
            matcher=make_lg("superpoint"),
            calibration=None,
            transform=local_transform,
        )

    if "wt_aliked_lg" in requested:
        channels["wt_aliked_lg"] = SimilarityPipeline(
            extractor=AlikedExtractor(max_num_keypoints=cfg.local_max_kp, device=device),
            matcher=make_lg("aliked"),
            calibration=None,
            transform=local_transform,
        )

    if "wt_disk_lg" in requested:
        channels["wt_disk_lg"] = SimilarityPipeline(
            extractor=DiskExtractor(max_num_keypoints=cfg.local_max_kp, device=device),
            matcher=make_lg("disk"),
            calibration=None,
            transform=local_transform,
        )

    if "wt_sift_lg" in requested:
        channels["wt_sift_lg"] = SimilarityPipeline(
            extractor=SiftExtractor(max_num_keypoints=cfg.local_max_kp, device=device),
            matcher=make_lg("sift"),
            calibration=None,
            transform=local_transform,
        )

    if cfg.enable_loftr or "wt_loftr" in requested:
        channels["wt_loftr"] = SimilarityPipeline(
            extractor=DataToMemory(),
            matcher=MatchLOFTR(
                pretrained="outdoor",
                init_threshold=0.2,
                apply_fine=False,
                batch_size=cfg.pair_batch_size,
                num_workers=cfg.pair_num_workers,
                collector=collector,
                device=device,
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
) -> dict[str, np.ndarray]:
    if not channels:
        return {}

    ds = make_image_dataset(meta_df, root=root, transform=None, load_label=True)
    out: dict[str, np.ndarray] = {}
    for name, pipe_fn in channels.items():
        base_transform = getattr(pipe_fn, "_base_transform", None)
        if base_transform is None:
            base_transform = getattr(pipe_fn, "transform", None)
            setattr(pipe_fn, "_base_transform", base_transform)
        pipe_fn.transform = compose_image_transforms(pre_transform, base_transform)

        _log(f"wildlife-tools channel start: {name} (pairs={len(pairs)})")
        t0 = time.perf_counter()
        try:
            raw = pipe_fn(ds, ds, pairs=pairs)
        except Exception as exc:
            if _is_empty_ransac_model_error(exc):
                _log(f"Skipping {name}: OpenCV RANSAC returned an empty model for this dataset split.")
                continue
            raise
        out[name] = _normalize_output(raw)
        _log(f"wildlife-tools channel done: {name} ({time.perf_counter() - t0:.1f}s)")
    return out
