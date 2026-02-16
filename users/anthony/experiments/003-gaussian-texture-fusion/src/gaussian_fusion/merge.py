"""Phase 2: Merge per-image vertex colors into a single per-vertex color map.

Weighted average in linear RGB, then convert to sRGB for output.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extract import linear_to_srgb


@dataclass
class MergedVertexColors:
    """Merged vertex colors from multiple views."""

    positions: np.ndarray  # [V, 3]
    colors: np.ndarray  # [V, 3] sRGB [0,1]
    confidence: np.ndarray  # [V,] total weight
    coverage: float  # fraction of vertices with any observation
    num_views: int  # number of input views


def merge_vertex_colors(
    npz_paths: list[Path],
    min_confidence: float = 0.01,
) -> MergedVertexColors:
    """Merge per-image vertex color extractions into final colors.

    Args:
        npz_paths: Paths to .npz files from extract phase.
        min_confidence: Minimum weight to consider a vertex "covered".

    Returns:
        MergedVertexColors with sRGB colors.
    """
    if not npz_paths:
        raise ValueError("No .npz paths provided")

    # Load first to get vertex count and positions
    first = np.load(npz_paths[0])
    V = first["colors"].shape[0]
    positions = first["positions"]

    # Accumulate in float64 for precision
    total_colors = np.zeros((V, 3), dtype=np.float64)
    total_weights = np.zeros(V, dtype=np.float64)

    for path in npz_paths:
        data = np.load(path)
        colors = data["colors"]
        weights = data["weights"]

        if colors.shape[0] != V:
            raise ValueError(
                f"Vertex count mismatch: expected {V}, got {colors.shape[0]} in {path}"
            )

        total_colors += colors.astype(np.float64)
        total_weights += weights.astype(np.float64)

    # Weighted average (colors are already weight*color from extract)
    mask = total_weights > min_confidence
    final_linear = np.zeros((V, 3), dtype=np.float32)
    final_linear[mask] = (total_colors[mask] / total_weights[mask, None]).astype(
        np.float32
    )

    # Convert linear RGB -> sRGB
    import torch

    final_srgb = linear_to_srgb(torch.from_numpy(final_linear)).clamp(0, 1).numpy()

    coverage = mask.sum() / V

    return MergedVertexColors(
        positions=positions.astype(np.float32),
        colors=final_srgb,
        confidence=total_weights.astype(np.float32),
        coverage=float(coverage),
        num_views=len(npz_paths),
    )


def save_merged(result: MergedVertexColors, path: str | Path):
    """Save merged vertex colors to .npz file."""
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


def load_merged(path: str | Path) -> MergedVertexColors:
    """Load merged vertex colors from .npz file."""
    data = np.load(path)
    return MergedVertexColors(
        positions=data["positions"],
        colors=data["colors"],
        confidence=data["confidence"],
        coverage=float(data["coverage"]),
        num_views=int(data["num_views"]),
    )
