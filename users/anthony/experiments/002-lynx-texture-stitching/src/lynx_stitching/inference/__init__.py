"""Fauna inference utilities."""

from .fauna import FaunaInference
from .uv_extract import (
    extract_dense_uv_texture,
    extract_hybrid_uv_texture,
    extract_uv_texture,
    project_image_to_uv,
)

__all__ = [
    "FaunaInference",
    "extract_dense_uv_texture",
    "extract_hybrid_uv_texture",
    "extract_uv_texture",
    "project_image_to_uv",
]
