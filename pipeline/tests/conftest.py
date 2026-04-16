"""Shared pytest fixtures for the animalclef test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def tiny_pair_df() -> pd.DataFrame:
    """Minimal pair frame with all columns needed by clustering / calibration."""
    return pd.DataFrame(
        {
            "i": [0, 0, 1, 2],
            "j": [1, 2, 2, 3],
            "sim_global": [0.95, 0.80, 0.92, 0.30],
            "rank_ij": [0, 1, 0, 1],
            "orient_same": [1, 1, 1, 0],
            "orient_missing": [0, 0, 0, 1],
            "mutual_topk": [1, 0, 1, 0],
            "common_nbrs": [3, 0, 2, 0],
            "p_same": [0.97, 0.82, 0.90, 0.12],
            "lg_superpoint_s08": [5, 0, 3, 0],
            "label": [1, 0, 1, 0],
        }
    )


@pytest.fixture
def cluster_cfg() -> dict:
    return {
        "tau_core": 0.95,
        "tau_expand": 0.85,
        "min_common_nbrs": 2,
        "min_lg_strong_matches": 3,
        "min_k_matches": 8,
        "leiden_resolution": 0.03,
        "leiden_edge_floor": 0.80,
        "leiden_n_iterations": -1,
        "leiden_max_comm_size": 0,
        "active_local_branches": ("lg_superpoint",),
        "cluster_method": "leiden",
        "known_attach_p": 0.9,
        "known_attach_margin": 0.05,
        "known_attach_support": 1,
    }


@pytest.fixture
def small_knn():
    """k=2 nearest neighbours over 4 rows with some cross-links."""
    idx = np.array(
        [
            [1, 2],
            [0, 2],
            [0, 1],
            [1, 0],
        ],
        dtype=np.int32,
    )
    sim = np.array(
        [
            [0.9, 0.8],
            [0.9, 0.7],
            [0.8, 0.7],
            [0.5, 0.4],
        ],
        dtype=np.float32,
    )
    return idx, sim
