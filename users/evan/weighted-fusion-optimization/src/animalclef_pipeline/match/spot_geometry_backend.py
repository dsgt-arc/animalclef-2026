from __future__ import annotations

import numpy as np

from ..preprocess.salamander_spots import SpotArtifactsBundle, cosine_similarity_matrix_from_vectors


def _to_01(sim: np.ndarray) -> np.ndarray:
    out = np.asarray(sim, dtype=np.float32).copy()
    finite = np.isfinite(out)
    out[finite] = 0.5 * (out[finite] + 1.0)
    return np.clip(out, 0.0, 1.0, out=out)


def compute_spot_geometry_matrices(
    *,
    artifacts: SpotArtifactsBundle,
    pairs: list[tuple[int, int]],
    channels: list[str],
) -> dict[str, np.ndarray]:
    requested = {str(x).strip().lower() for x in channels}
    out: dict[str, np.ndarray] = {}

    if "spot_constellation" in requested:
        sim = cosine_similarity_matrix_from_vectors(
            artifacts.constellation_desc,
            pairs=pairs,
        )
        out["spot_constellation"] = _to_01(sim)

    if "spot_delaunay" in requested:
        sim = cosine_similarity_matrix_from_vectors(
            artifacts.delaunay_desc,
            pairs=pairs,
        )
        out["spot_delaunay"] = _to_01(sim)

    return out


__all__ = ["compute_spot_geometry_matrices"]
