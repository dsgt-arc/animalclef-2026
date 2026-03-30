from __future__ import annotations

import numpy as np

from ..config import PipelineConfig
from ..embed.pipeline import compute_global_similarity
from ..preprocess import build_pre_transform_for_mode, resolve_preprocess_mode


def resolve_multiview_pool(method: str) -> str:
    m = str(method).strip().lower()
    if m in {"avg", "mean", "average"}:
        return "average"
    if m in {"max", "maximum"}:
        return "max"
    raise ValueError(
        f"Unsupported preprocessing.multiview_pool='{method}'. "
        "Use one of: average, max."
    )


def resolve_global_view_modes(cfg: PipelineConfig, dataset_name: str) -> list[str]:
    default_mode = resolve_preprocess_mode(cfg.preprocessing, dataset_name)
    raw_modes = [str(m).strip().lower() for m in cfg.preprocessing.multiview_modes if str(m).strip()]
    if not raw_modes:
        return [default_mode]

    resolved: list[str] = []
    for mode in raw_modes:
        use_mode = default_mode if mode in {"default", "dataset_default"} else mode
        if use_mode not in resolved:
            resolved.append(use_mode)
    return resolved or [default_mode]


def run_embedding(
    *,
    cfg: PipelineConfig,
    dataset_name: str,
    meta_df,
    root: str,
    pipes,
    view_modes: list[str],
    pool_method: str,
    row_transform: object | None = None,
) -> np.ndarray:
    """Compute pooled global similarity across one or more preprocessing views."""
    view_sims: list[np.ndarray] = []
    for mode in view_modes:
        view_tf = build_pre_transform_for_mode(
            cfg.preprocessing,
            mode,
            runtime_device=cfg.runtime.device,
            dataset_name=dataset_name,
        )
        sim, _ = compute_global_similarity(
            meta_df,
            root=root,
            pipes=pipes,
            pre_transform=view_tf,
            row_transform=row_transform,
        )
        view_sims.append(np.asarray(sim, dtype=np.float32))

    if not view_sims:
        raise RuntimeError(
            f"No global similarity views computed for dataset '{dataset_name}' and modes={view_modes}."
        )
    if len(view_sims) == 1:
        return view_sims[0]

    stack = np.stack(view_sims, axis=0)
    if pool_method == "average":
        return np.mean(stack, axis=0, dtype=np.float32)
    if pool_method == "max":
        return np.max(stack, axis=0).astype(np.float32)
    raise RuntimeError(f"Unhandled multiview pool method: {pool_method}")


__all__ = [
    "resolve_multiview_pool",
    "resolve_global_view_modes",
    "run_embedding",
]
