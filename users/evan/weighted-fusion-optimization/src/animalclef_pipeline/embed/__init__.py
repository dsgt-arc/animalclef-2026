"""Embedding submodules for global feature pipelines."""

from .pipeline import GlobalPipeline, build_global_pipelines, compute_global_similarity

__all__ = [
    "GlobalPipeline",
    "build_global_pipelines",
    "compute_global_similarity",
]
