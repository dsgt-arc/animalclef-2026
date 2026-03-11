from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..graph import build_connectivity_from_pairs
from ..shortlist import build_knn_from_similarity, build_pairs_from_knn, top_b_from_knn


@dataclass
class ShortlistResult:
    knn_indices: np.ndarray
    knn_scores: np.ndarray
    pairs: list[tuple[int, int]]
    b_effective: int
    local_pairs: list[tuple[int, int]]
    connectivity: object | None


def run_shortlist(
    sim01: np.ndarray,
    *,
    k: int,
    b: int,
    mutual_knn: bool,
    with_connectivity: bool = True,
) -> ShortlistResult:
    knn_idx, knn_scores = build_knn_from_similarity(sim01, k=k)
    pairs = build_pairs_from_knn(knn_idx, mutual=mutual_knn)
    knn_topb, _, b_eff = top_b_from_knn(knn_idx, knn_scores, b=b)
    local_pairs = build_pairs_from_knn(knn_topb, mutual=mutual_knn)
    connectivity = build_connectivity_from_pairs(int(sim01.shape[0]), pairs) if with_connectivity else None
    return ShortlistResult(
        knn_indices=knn_idx,
        knn_scores=knn_scores,
        pairs=pairs,
        b_effective=int(b_eff),
        local_pairs=local_pairs,
        connectivity=connectivity,
    )


__all__ = ["ShortlistResult", "run_shortlist"]
