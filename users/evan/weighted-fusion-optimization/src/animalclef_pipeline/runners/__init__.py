"""Pipeline runners: cross-validation, ablation sweeps, etc.

This module intentionally uses lazy attribute loading to avoid importing heavy
runner modules (and `main`) during package import.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["run_cross_validation", "run_embedding_only", "run_pair_benchmark"]


def __getattr__(name: str) -> Any:
    if name == "run_cross_validation":
        return import_module(".cross_val", __name__).run_cross_validation
    if name == "run_embedding_only":
        return import_module(".embedding_only", __name__).run_embedding_only
    if name == "run_pair_benchmark":
        return import_module(".pair_benchmark", __name__).run_pair_benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
