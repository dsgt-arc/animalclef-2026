from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..graph import build_connectivity_from_pairs
from ..shortlist import (
    apply_retrieval_rerank,
    build_knn_from_similarity,
    build_pairs_from_knn,
    top_b_from_knn,
)


@dataclass
class ShortlistResult:
    knn_indices: np.ndarray
    knn_scores: np.ndarray
    pairs: list[tuple[int, int]]
    b_effective: int
    local_pairs: list[tuple[int, int]]
    connectivity: object | None
    rerank_metadata: dict[str, object]


def run_shortlist(
    sim01: np.ndarray,
    *,
    k: int,
    b: int,
    mutual_knn: bool,
    rerank_cfg,
    with_connectivity: bool = True,
) -> ShortlistResult:
    retrieval_sim, rerank_metadata = apply_retrieval_rerank(sim01, rerank_cfg)
    knn_idx, knn_scores = build_knn_from_similarity(retrieval_sim, k=k)
    pairs = build_pairs_from_knn(knn_idx, mutual=mutual_knn)
    knn_topb, _, b_eff = top_b_from_knn(knn_idx, knn_scores, b=b)
    local_pairs = build_pairs_from_knn(knn_topb, mutual=mutual_knn)
    connectivity = build_connectivity_from_pairs(int(retrieval_sim.shape[0]), pairs) if with_connectivity else None
    return ShortlistResult(
        knn_indices=knn_idx,
        knn_scores=knn_scores,
        pairs=pairs,
        b_effective=int(b_eff),
        local_pairs=local_pairs,
        connectivity=connectivity,
        rerank_metadata=rerank_metadata,
    )


__all__ = ["ShortlistResult", "run_shortlist"]
