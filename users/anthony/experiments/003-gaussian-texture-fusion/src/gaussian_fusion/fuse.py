"""Phase 2: Gaussian-weighted surfel fusion into per-vertex colors.

Replaces the old merge.py (simple weighted averaging).  Uses a spatial
cKDTree over surfel positions so texture resolution is decoupled from
mesh vertex density.

Output format is compatible with gf-render (same .npz keys as merge).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extract import linear_to_srgb


@dataclass
class FuseResult:
    """Fused vertex colors from multiple surfel clouds."""

    positions: np.ndarray  # [V, 3] canonical vertex positions
    colors: np.ndarray  # [V, 3] sRGB [0,1]
    confidence: np.ndarray  # [V,] total accumulated weight
    coverage: float  # fraction of vertices with observations
    num_views: int  # number of input surfel clouds


def fuse_surfels(
    surfel_paths: list[Path],
    canonical_v_pos: np.ndarray,
    sigma: float = 0.005,
    k_neighbors: int = 32,
    min_confidence: float = 0.01,
) -> FuseResult:
    """Fuse surfel clouds into per-vertex colors via Gaussian-weighted averaging.

    For each canonical vertex, queries the k-nearest surfels and computes:
        w_total = sum( exp(-d² / 2σ²) × surfel.weight )
        color   = sum( w_i × surfel.color ) / w_total

    Args:
        surfel_paths: Paths to surfel .npz files.
        canonical_v_pos: Canonical mesh vertex positions [V, 3].
        sigma: Gaussian kernel bandwidth (spatial units).
        k_neighbors: Number of nearest surfels to query per vertex.
        min_confidence: Minimum total weight to consider a vertex "covered".

    Returns:
        FuseResult with sRGB colors, compatible with gf-render.
    """
    from scipy.spatial import cKDTree

    from .extract import load_surfels

    if not surfel_paths:
        raise ValueError("No surfel paths provided")

    # Concatenate all surfel clouds
    all_pos = []
    all_color = []
    all_weight = []

    for path in surfel_paths:
        cloud = load_surfels(path)
        if cloud.canonical_pos.shape[0] == 0:
            continue
        all_pos.append(cloud.canonical_pos)
        all_color.append(cloud.color)
        all_weight.append(cloud.weight)

    if not all_pos:
        V = canonical_v_pos.shape[0]
        return FuseResult(
            positions=canonical_v_pos.astype(np.float32),
            colors=np.zeros((V, 3), dtype=np.float32),
            confidence=np.zeros(V, dtype=np.float32),
            coverage=0.0,
            num_views=len(surfel_paths),
        )

    surfel_pos = np.concatenate(all_pos, axis=0)  # [S, 3]
    surfel_color = np.concatenate(all_color, axis=0)  # [S, 3]
    surfel_weight = np.concatenate(all_weight, axis=0)  # [S,]

    # Build spatial index
    tree = cKDTree(surfel_pos)

    V = canonical_v_pos.shape[0]
    k = min(k_neighbors, surfel_pos.shape[0])
    sigma2 = 2.0 * sigma * sigma

    # Query nearest surfels for all vertices at once
    dists, indices = tree.query(canonical_v_pos, k=k)  # [V, k]

    # Handle k=1 edge case (query returns 1D arrays)
    if k == 1:
        dists = dists[:, np.newaxis]
        indices = indices[:, np.newaxis]

    # Gaussian weights: exp(-d²/2σ²) × surfel confidence
    gaussian_w = np.exp(-(dists**2) / sigma2)  # [V, k]
    surfel_w = surfel_weight[indices]  # [V, k]
    total_w = gaussian_w * surfel_w  # [V, k]

    # Weighted color accumulation in float64 for precision
    surfel_c = surfel_color[indices]  # [V, k, 3]
    weighted_color = (total_w[..., np.newaxis] * surfel_c).sum(axis=1)  # [V, 3]
    weight_sum = total_w.sum(axis=1)  # [V]

    # Normalize
    covered = weight_sum > min_confidence
    final_linear = np.zeros((V, 3), dtype=np.float32)
    final_linear[covered] = (
        weighted_color[covered] / weight_sum[covered, np.newaxis]
    ).astype(np.float32)

    # Linear → sRGB
    import torch

    final_srgb = linear_to_srgb(torch.from_numpy(final_linear)).clamp(0, 1).numpy()

    coverage = float(covered.sum()) / V

    return FuseResult(
        positions=canonical_v_pos.astype(np.float32),
        colors=final_srgb,
        confidence=weight_sum.astype(np.float32),
        coverage=coverage,
        num_views=len(surfel_paths),
    )


def save_fused(result: FuseResult, path: str | Path):
    """Save fused result to .npz (compatible with old merge format)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        positions=result.positions,
        colors=result.colors,
        confidence=result.confidence,
        coverage=np.array(result.coverage),
        num_views=np.array(result.num_views),
    )


def load_fused(path: str | Path) -> FuseResult:
    """Load fused result from .npz."""
    data = np.load(path)
    return FuseResult(
        positions=data["positions"],
        colors=data["colors"],
        confidence=data["confidence"],
        coverage=float(data["coverage"]),
        num_views=int(data["num_views"]),
    )
