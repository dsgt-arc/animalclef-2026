"""Tests for retrieval pair-enumeration helpers (CPU-only)."""

from __future__ import annotations

import numpy as np

from animalclef.tasks.retrieval import (
    build_neighbor_sets,
    directed_pairs,
    unique_sym_pairs,
)


def test_build_neighbor_sets_shape(small_knn):
    idx, _ = small_knn
    nbrs = build_neighbor_sets(idx)
    assert len(nbrs) == 4
    assert nbrs[0] == {1, 2}
    assert nbrs[3] == {1, 0}


def test_unique_sym_pairs_dedupes(small_knn):
    idx, sim = small_knn
    pairs = unique_sym_pairs(idx, sim)
    # Row 0 emits (0,1), (0,2). Row 1 emits (0,1) [dup], (1,2).
    # Row 2 emits (0,2) [dup], (1,2) [dup]. Row 3 emits (1,3) and (0,3).
    as_sorted = sorted((a, b) for a, b, *_ in pairs)
    assert as_sorted == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
    # All pairs have i < j
    for a, b, _, _ in pairs:
        assert a < b


def test_unique_sym_pairs_skips_self():
    idx = np.array([[0, 1]], dtype=np.int32)
    sim = np.array([[1.0, 0.5]], dtype=np.float32)
    pairs = unique_sym_pairs(idx, sim)
    # (0,0) skipped; only (0,1) remains.
    assert pairs == [(0, 1, 0.5, 1)]


def test_directed_pairs_keeps_all(small_knn):
    idx, sim = small_knn
    pairs = directed_pairs(idx, sim)
    # 4 rows x 2 neighbours each = 8 pairs.
    assert len(pairs) == 8
    # The (i, j) match knn_idx row/col exactly.
    for row_idx, row in enumerate(idx):
        for rank, j in enumerate(row):
            assert (row_idx, int(j), float(sim[row_idx, rank]), rank) in pairs
