from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..config import GlobalConfig
from ..data import make_image_dataset
from ..logging import log as _log
from ..preprocess import compose_image_transforms, transform_uses_cuda
from ..utils import cosine_to_01
from .base import normalize_model_key
from .megadescriptor import (
    MEGADESCRIPTOR_ALIASES,
    MEGADESCRIPTOR_DEFAULT_NAME,
    build_megadescriptor_model,
    build_megadescriptor_transform,
)
from .miewid import (
    MIEWID_ALIASES,
    MIEWID_DEFAULT_NAME,
    build_miewid_model,
    build_miewid_transform,
)


@dataclass
class GlobalPipeline:
    name: str
    tta_group: str
    tta_variant: str
    image_size: int
    base_transform: object
    extractor: object
    pipeline: object


def _run_extractor_with_safe_workers(
    extractor: object,
    dataset,
    *,
    transform: object | None,
    context: str,
):
    requested_workers = getattr(extractor, "num_workers", None)
    if requested_workers is None or not transform_uses_cuda(transform):
        return extractor(dataset)

    try:
        requested_workers_int = int(requested_workers)
    except (TypeError, ValueError):
        return extractor(dataset)
    if requested_workers_int <= 0:
        return extractor(dataset)

    _log(
        f"{context}: forcing extractor.num_workers=0 because preprocessing transform uses CUDA "
        "and DataLoader workers cannot safely initialize CUDA after fork."
    )
    extractor.num_workers = 0
    try:
        return extractor(dataset)
    finally:
        extractor.num_workers = requested_workers


def _build_pipeline_variants(
    *,
    base_name: str,
    image_size: int,
    extractor: object,
    transform_builder: Callable[[int, bool, bool, str, int], object],
    tta_hflip: bool,
    tta_vflip: bool,
    resize_mode: str,
    pad_fill: int,
) -> list[GlobalPipeline]:
    from wildlife_tools.similarity import CosineSimilarity, SimilarityPipeline

    base_transform = transform_builder(image_size, False, False, resize_mode, pad_fill)
    out = [
        GlobalPipeline(
            name=base_name,
            tta_group=base_name,
            tta_variant="base",
            image_size=image_size,
            base_transform=base_transform,
            extractor=extractor,
            pipeline=SimilarityPipeline(
                extractor=extractor,
                matcher=CosineSimilarity(),
                calibration=None,
                transform=base_transform,
            ),
        )
    ]

    if tta_hflip:
        hflip_transform = transform_builder(image_size, True, False, resize_mode, pad_fill)
        out.append(
            GlobalPipeline(
                name=f"{base_name}-hflip",
                tta_group=base_name,
                tta_variant="hflip",
                image_size=image_size,
                base_transform=hflip_transform,
                extractor=extractor,
                pipeline=SimilarityPipeline(
                    extractor=extractor,
                    matcher=CosineSimilarity(),
                    calibration=None,
                    transform=hflip_transform,
                ),
            )
        )
    if tta_vflip:
        vflip_transform = transform_builder(image_size, False, True, resize_mode, pad_fill)
        out.append(
            GlobalPipeline(
                name=f"{base_name}-vflip",
                tta_group=base_name,
                tta_variant="vflip",
                image_size=image_size,
                base_transform=vflip_transform,
                extractor=extractor,
                pipeline=SimilarityPipeline(
                    extractor=extractor,
                    matcher=CosineSimilarity(),
                    calibration=None,
                    transform=vflip_transform,
                ),
            )
        )
    if tta_hflip and tta_vflip:
        hvflip_transform = transform_builder(image_size, True, True, resize_mode, pad_fill)
        out.append(
            GlobalPipeline(
                name=f"{base_name}-hvflip",
                tta_group=base_name,
                tta_variant="hvflip",
                image_size=image_size,
                base_transform=hvflip_transform,
                extractor=extractor,
                pipeline=SimilarityPipeline(
                    extractor=extractor,
                    matcher=CosineSimilarity(),
                    calibration=None,
                    transform=hvflip_transform,
                ),
            )
        )
    return out


def _build_miew_pipelines(cfg: GlobalConfig, device: str) -> list[GlobalPipeline]:
    from wildlife_tools.features import DeepFeatures

    model = build_miewid_model(cfg.miew_model_tag, device=device)
    extractor = DeepFeatures(
        model=model,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=device,
    )
    return _build_pipeline_variants(
        base_name=MIEWID_DEFAULT_NAME,
        image_size=cfg.miew_image_size,
        extractor=extractor,
        transform_builder=build_miewid_transform,
        tta_hflip=cfg.tta_hflip,
        tta_vflip=cfg.tta_vflip,
        resize_mode=cfg.resize_mode,
        pad_fill=cfg.resize_pad_fill,
    )


def _build_mega_pipelines(cfg: GlobalConfig, device: str) -> list[GlobalPipeline]:
    from wildlife_tools.features import DeepFeatures

    model = build_megadescriptor_model(cfg.mega_model_name, device=device)
    extractor = DeepFeatures(
        model=model,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=device,
    )
    return _build_pipeline_variants(
        base_name=MEGADESCRIPTOR_DEFAULT_NAME,
        image_size=cfg.mega_image_size,
        extractor=extractor,
        transform_builder=build_megadescriptor_transform,
        tta_hflip=cfg.tta_hflip,
        tta_vflip=cfg.tta_vflip,
        resize_mode=cfg.resize_mode,
        pad_fill=cfg.resize_pad_fill,
    )


def build_global_pipelines(cfg: GlobalConfig, device: str) -> list[GlobalPipeline]:
    out: list[GlobalPipeline] = []

    model_key = normalize_model_key(cfg.primary_model)
    if model_key in MIEWID_ALIASES:
        out.extend(_build_miew_pipelines(cfg, device=device))
    elif model_key in MEGADESCRIPTOR_ALIASES:
        out.extend(_build_mega_pipelines(cfg, device=device))
    else:
        raise ValueError(f"Unsupported global primary_model: {cfg.primary_model}")

    if cfg.secondary_model:
        sec_key = normalize_model_key(cfg.secondary_model)
        has_miew = any(p.name.startswith(MIEWID_DEFAULT_NAME) for p in out)
        has_mega = any(p.name.startswith(MEGADESCRIPTOR_DEFAULT_NAME) for p in out)
        if sec_key in MIEWID_ALIASES and not has_miew:
            out.extend(_build_miew_pipelines(cfg, device=device))
        elif sec_key in MEGADESCRIPTOR_ALIASES and not has_mega:
            out.extend(_build_mega_pipelines(cfg, device=device))

    return out


def compute_global_similarity(
    meta_df,
    root: str,
    pipes: list[GlobalPipeline],
    weights: list[float] | None = None,
    pre_transform: object | None = None,
    row_transform: object | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not pipes:
        raise ValueError("At least one global pipeline is required")

    # Group view variants by model so TTA is fused in embedding space
    # (orig/flip features are combined before similarity), matching the
    # "feature-level TTA" behavior used by reference scripts.
    grouped: dict[str, list[GlobalPipeline]] = {}
    group_order: list[str] = []
    for pipe in pipes:
        if pipe.tta_group not in grouped:
            grouped[pipe.tta_group] = []
            group_order.append(pipe.tta_group)
        grouped[pipe.tta_group].append(pipe)

    n_groups = len(group_order)
    if n_groups == 0:
        raise RuntimeError("No global pipeline groups found")

    if weights is None:
        group_weights = {name: 1.0 / n_groups for name in group_order}
    elif len(weights) == n_groups:
        group_weights = {name: float(weights[i]) for i, name in enumerate(group_order)}
    elif len(weights) == len(pipes):
        group_weights = {name: 0.0 for name in group_order}
        for pipe, w in zip(pipes, weights):
            group_weights[pipe.tta_group] += float(w)
    else:
        raise ValueError(
            f"weights length mismatch: got {len(weights)}, expected {n_groups} (per model) "
            f"or {len(pipes)} (per view)."
        )

    per_model: dict[str, np.ndarray] = {}
    fused: np.ndarray | None = None

    n_rows = int(len(meta_df))
    for group_name in group_order:
        view_pipes = grouped[group_name]
        emb_sum: np.ndarray | None = None
        for p in view_pipes:
            transform = compose_image_transforms(pre_transform, p.base_transform)
            ds = make_image_dataset(
                meta_df,
                root=root,
                transform=transform,
                load_label=True,
                row_transform=row_transform,
            )
            raw_emb = _run_extractor_with_safe_workers(
                p.extractor,
                ds,
                transform=transform,
                context=f"Global pipeline '{p.name}'",
            )
            emb = _as_embedding_matrix(raw_emb)
            if emb.ndim != 2:
                raise ValueError(
                    f"Expected 2D embedding matrix for {p.name}, got shape={emb.shape}"
                )
            if emb.shape[0] != n_rows:
                raise ValueError(
                    f"Embedding row mismatch for {p.name}: got {emb.shape[0]}, expected {n_rows}"
                )

            if emb_sum is None:
                emb_sum = emb
            else:
                emb_sum += emb

        if emb_sum is None:
            raise RuntimeError(f"No embeddings produced for group '{group_name}'")

        norms = np.linalg.norm(emb_sum, axis=1, keepdims=True)
        emb_norm = emb_sum / np.clip(norms, 1e-12, None)
        cos = np.clip(emb_norm @ emb_norm.T, -1.0, 1.0).astype(np.float32)
        sim01 = cosine_to_01(cos)
        per_model[group_name] = sim01
        w = float(group_weights[group_name])
        if fused is None:
            fused = w * sim01
        else:
            fused += w * sim01

    if fused is None:
        raise RuntimeError("Failed to compute global similarity")

    return fused.astype(np.float32), per_model


def _as_embedding_matrix(raw_emb) -> np.ndarray:
    """Coerce common extractor outputs into a 2D float32 embedding matrix."""
    # wildlife_tools.features.DeepFeatures returns a FeatureDataset wrapper.
    if hasattr(raw_emb, "features"):
        raw_emb = raw_emb.features

    if hasattr(raw_emb, "detach"):
        raw_emb = raw_emb.detach()
        if hasattr(raw_emb, "cpu"):
            raw_emb = raw_emb.cpu()
        if hasattr(raw_emb, "numpy"):
            raw_emb = raw_emb.numpy()
    elif isinstance(raw_emb, dict) and raw_emb:
        raw_emb = next(iter(raw_emb.values()))
    elif isinstance(raw_emb, (tuple, list)) and raw_emb:
        raw_emb = raw_emb[0]

    return np.asarray(raw_emb, dtype=np.float32)


__all__ = [
    "GlobalPipeline",
    "build_global_pipelines",
    "compute_global_similarity",
]
