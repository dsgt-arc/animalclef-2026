from __future__ import annotations

import numpy as np


def gate_pairs(
    pairs: list[tuple[int, int]],
    sim01: np.ndarray,
    low_threshold: float,
    high_threshold: float,
) -> list[tuple[int, int]]:
    """Filter candidate pairs by global similarity window [low, high].

    Only pairs with finite similarity and scores within the threshold window
    are kept. Pair order is preserved.
    """
    sim = np.asarray(sim01)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"sim01 must be square, got shape {sim.shape}")

    low = float(low_threshold)
    high = float(high_threshold)
    if low > high:
        raise ValueError(f"low_threshold must be <= high_threshold, got {low} > {high}")

    n = int(sim.shape[0])
    out: list[tuple[int, int]] = []
    for i, j in pairs:
        ii = int(i)
        jj = int(j)
        if ii == jj:
            continue
        if ii < 0 or jj < 0 or ii >= n or jj >= n:
            continue
        score = float(sim[ii, jj])
        if not np.isfinite(score):
            continue
        if low <= score <= high:
            out.append((ii, jj))
    return out


__all__ = ["gate_pairs"]
