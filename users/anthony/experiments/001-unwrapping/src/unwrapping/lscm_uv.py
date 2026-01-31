"""LSCM-based UV unwrapping via libigl.

Uses Least Squares Conformal Maps (LSCM) which pins only 2 vertices and
minimizes conformal (angle) distortion. Better than Tutte embedding for
irregular seal shapes since the boundary is free to float.
"""

import warnings

import igl
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial.distance import cdist

from unwrapping.laplacian_uv import build_mesh, find_boundary_vertices

# Target maximum number of mesh vertices (keeps memory and solve time reasonable).
_MAX_VERTICES = 30_000


def compute_uv_coords_lscm(
    mask: np.ndarray,
    normals: np.ndarray,
    subsample: int = 1,
    max_vertices: int = _MAX_VERTICES,
) -> np.ndarray:
    """Compute UV coordinates via LSCM (Least Squares Conformal Maps).

    Constructs a 3D surface using pixel (x, y) coordinates and surface normal
    z-component as depth, then solves LSCM with two pinned boundary vertices.

    If the number of foreground pixels exceeds *max_vertices*, the subsample
    factor is increased automatically and the UV coordinates are interpolated
    back to every foreground pixel.

    Args:
        mask: Binary mask (H, W).
        normals: Surface normals (H, W, 3).
        subsample: Vertex subsampling factor (may be increased automatically).
        max_vertices: Maximum mesh vertices before auto-subsampling kicks in.

    Returns:
        uv_coords: (H, W, 2) array with UV values for masked pixels,
                   zeros elsewhere.  Compatible with unwrap_texture().
    """
    h, w = mask.shape[:2]
    uv_out = np.zeros((h, w, 2), dtype=np.float32)

    n_fg = int(mask.sum())
    if n_fg < 3:
        return uv_out

    # --- auto-subsample ---
    effective_sub = subsample
    n_after_sub = (n_fg + effective_sub - 1) // effective_sub
    if n_after_sub > max_vertices:
        effective_sub = max(subsample, (n_fg + max_vertices - 1) // max_vertices)
        n_after_sub = (n_fg + effective_sub - 1) // effective_sub

    need_interpolation = effective_sub > 1

    # Build mesh on (possibly subsampled) foreground
    points, pixel_indices, tri = build_mesh(mask, subsample=effective_sub)

    if len(points) < 3:
        return uv_out

    # Normals at mesh vertices
    normals_at_verts = normals[pixel_indices[:, 0], pixel_indices[:, 1]]

    # Construct 3D vertices: (x, y, normal_z) gives LSCM actual surface curvature
    V = np.column_stack([points, normals_at_verts[:, 2]]).astype(np.float64)
    F = tri.simplices.astype(np.int32)

    # Find boundary and pick the two farthest-apart boundary vertices
    boundary_mask_arr, boundary_order = find_boundary_vertices(tri, len(points))

    if len(boundary_order) < 2:
        return uv_out

    boundary_pts = points[boundary_order]
    dists = cdist(boundary_pts, boundary_pts)
    i, j = np.unravel_index(dists.argmax(), dists.shape)
    b = np.array([boundary_order[i], boundary_order[j]], dtype=np.int32)
    bc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)

    # Solve LSCM (libigl 2.x returns (uv, Q) tuple)
    try:
        uv, _Q = igl.lscm(V, F, b, bc)
    except Exception as e:
        warnings.warn(f"LSCM solver failed: {e}")
        return uv_out

    if uv is None or np.isnan(uv).any():
        warnings.warn("LSCM solver returned invalid UV coordinates.")
        return uv_out

    # Normalize to [0, 1]
    uv_min = uv.min(axis=0)
    uv_max = uv.max(axis=0)
    uv_range = uv_max - uv_min
    uv_range = np.where(uv_range > 0, uv_range, 1.0)
    uv = (uv - uv_min) / uv_range

    if not need_interpolation:
        rows = pixel_indices[:, 0]
        cols = pixel_indices[:, 1]
        uv_out[rows, cols] = uv.astype(np.float32)
    else:
        # Interpolate UV from subsampled mesh to all foreground pixels
        all_ys, all_xs = np.where(mask)
        all_query = np.stack([all_xs, all_ys], axis=1).astype(np.float64)

        interp = LinearNDInterpolator(points, uv)
        uv_all = interp(all_query)

        # Fill NaN (outside convex hull) with nearest neighbour
        nan_mask = np.isnan(uv_all[:, 0])
        if nan_mask.any():
            nn_interp = NearestNDInterpolator(points, uv)
            uv_all[nan_mask] = nn_interp(all_query[nan_mask])

        uv_out[all_ys, all_xs] = uv_all.astype(np.float32)

    return uv_out
