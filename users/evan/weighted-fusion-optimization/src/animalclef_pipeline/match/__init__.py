from __future__ import annotations

from .base import MatchStats, PairwiseMatcher
from .features import (
    compute_inlier_ratio,
    compute_match_ratio,
    match_count_from_indices,
    match_score_from_stats,
    normalize_similarity_output,
    summarize_match_stats,
)
from .gating import gate_pairs
from .kornia_backend import build_kornia_channels, compute_kornia_matrices
from .lightglue import build_kornia_lightglue_matcher, build_wildlife_counts_collector, build_wildlife_lightglue_matcher
from .loftr import build_kornia_loftr_matcher, build_wildlife_loftr_matcher
from .wildlife_backend import build_wildlife_tools_channels, compute_wildlife_tools_matrices

__all__ = [
    "MatchStats",
    "PairwiseMatcher",
    "build_kornia_channels",
    "build_kornia_lightglue_matcher",
    "build_kornia_loftr_matcher",
    "build_wildlife_tools_channels",
    "build_wildlife_counts_collector",
    "build_wildlife_lightglue_matcher",
    "build_wildlife_loftr_matcher",
    "compute_inlier_ratio",
    "compute_kornia_matrices",
    "compute_match_ratio",
    "compute_wildlife_tools_matrices",
    "gate_pairs",
    "match_count_from_indices",
    "match_score_from_stats",
    "normalize_similarity_output",
    "summarize_match_stats",
]
