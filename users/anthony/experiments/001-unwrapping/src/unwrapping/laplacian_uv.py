"""Laplacian-based UV unwrapping via Tutte embedding.

Deterministic, CPU-only alternative to the MLP UV mapping pipeline.
Produces (H, W, 2) UV arrays compatible with unwrap_texture().
"""

import warnings

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse import diags as sparse_diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsqr, spsolve
from scipy.spatial import Delaunay

# Target maximum number of mesh vertices (keeps memory and solve time reasonable).
_MAX_VERTICES = 30_000


def build_mesh(
    mask: np.ndarray, subsample: int = 1
) -> tuple[np.ndarray, np.ndarray, Delaunay]:
    """Delaunay triangulate foreground pixels from a binary mask.

    Args:
        mask: Binary mask (H, W).
        subsample: Keep every Nth foreground pixel (1 = all).

    Returns:
        points: (M, 2) float array of (x, y) pixel coordinates.
        pixel_indices: (M, 2) int array of (row, col) indices into the mask.
        tri: scipy.spatial.Delaunay triangulation.
    """
    ys, xs = np.where(mask)
    if subsample > 1:
        idx = np.arange(0, len(ys), subsample)
        ys, xs = ys[idx], xs[idx]

    pixel_indices = np.stack([ys, xs], axis=1)  # (M, 2)  row, col
    points = np.stack([xs, ys], axis=1).astype(np.float64)  # (M, 2)  x, y

    tri = Delaunay(points)

    # --- keep only the largest connected component ---
    n_pts = len(points)
    simplices = tri.simplices

    # Build adjacency with COO for speed
    edges = np.concatenate(
        [simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]]
    )
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(n_pts, n_pts)).tocsr()

    n_comp, labels = connected_components(adj, directed=False)
    if n_comp > 1:
        sizes = np.bincount(labels)
        largest = np.argmax(sizes)
        keep = labels == largest
        warnings.warn(
            f"Mesh has {n_comp} components; keeping largest "
            f"({sizes[largest]} of {n_pts} vertices)."
        )
        points = points[keep]
        pixel_indices = pixel_indices[keep]
        # rebuild Delaunay on the filtered points
        tri = Delaunay(points)

    return points, pixel_indices, tri


def find_boundary_vertices(
    tri: Delaunay, n_points: int
) -> tuple[np.ndarray, np.ndarray]:
    """Find boundary vertices and order them into a CCW loop.

    Args:
        tri: Delaunay triangulation.
        n_points: Number of vertices.

    Returns:
        boundary_mask: (n_points,) bool array.
        boundary_order: 1-D int array of vertex indices in CCW order.
    """
    simplices = tri.simplices
    edge_count: dict[tuple[int, int], int] = {}
    for s in simplices:
        for i in range(3):
            a, b = int(s[i]), int(s[(i + 1) % 3])
            edge = (min(a, b), max(a, b))
            edge_count[edge] = edge_count.get(edge, 0) + 1

    # Boundary edges appear exactly once
    boundary_edges: list[tuple[int, int]] = [e for e, c in edge_count.items() if c == 1]

    boundary_set: set[int] = set()
    adj: dict[int, list[int]] = {}
    for a, b in boundary_edges:
        boundary_set.update([a, b])
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    boundary_mask = np.zeros(n_points, dtype=bool)
    boundary_mask[list(boundary_set)] = True

    # Walk the boundary to get an ordered loop
    ordered = _walk_boundary(adj, boundary_set, tri.points)

    return boundary_mask, np.asarray(ordered, dtype=np.intp)


def _walk_boundary(
    adj: dict[int, list[int]],
    boundary_set: set[int],
    points: np.ndarray,
) -> list[int]:
    """Walk boundary edges to produce an ordered loop.

    Falls back to angle-from-centroid ordering if the graph walk fails.
    """
    if not boundary_set:
        return []

    try:
        start = next(iter(boundary_set))
        ordered = [start]
        visited = {start}
        current = start
        while True:
            neighbors = [n for n in adj[current] if n not in visited]
            if not neighbors:
                break
            current = neighbors[0]
            ordered.append(current)
            visited.add(current)
        if len(ordered) == len(boundary_set):
            return ordered
    except Exception:
        pass

    # Fallback: sort by angle from centroid
    bv = np.array(list(boundary_set))
    cx, cy = points[bv].mean(axis=0)
    angles = np.arctan2(points[bv, 1] - cy, points[bv, 0] - cx)
    return bv[np.argsort(angles)].tolist()


def compute_cotangent_weights(
    points: np.ndarray,
    simplices: np.ndarray,
    normals_at_points: np.ndarray,
    clamp_min: float = 1e-6,
) -> csc_matrix:
    """Compute cotangent-weight Laplacian with curvature scaling.

    Args:
        points: (M, 2) vertex positions.
        simplices: (T, 3) triangle vertex indices.
        normals_at_points: (M, 3) surface normals at each vertex.
        clamp_min: Minimum weight (clamp negative/small weights).

    Returns:
        L: (M, M) sparse CSC Laplacian where each row sums to zero.
    """
    n = len(points)

    # Collect COO entries for all edges across all triangles
    coo_rows: list[np.ndarray] = []
    coo_cols: list[np.ndarray] = []
    coo_data: list[np.ndarray] = []

    i0, i1, i2 = simplices[:, 0], simplices[:, 1], simplices[:, 2]
    p0, p1, p2 = points[i0], points[i1], points[i2]

    for ia, ib, ic, pa, pb, pc in [
        (i0, i1, i2, p0, p1, p2),  # angle at vertex 0 → weight for edge 1-2
        (i1, i2, i0, p1, p2, p0),  # angle at vertex 1 → weight for edge 2-0
        (i2, i0, i1, p2, p0, p1),  # angle at vertex 2 → weight for edge 0-1
    ]:
        v1 = pb - pa  # (T, 2)
        v2 = pc - pa  # (T, 2)
        cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        dot = (v1 * v2).sum(axis=1)
        cot = dot / (cross + 1e-12)

        n_b = normals_at_points[ib]
        n_c = normals_at_points[ic]
        curv = 1.0 + 0.5 * (1.0 - np.clip((n_b * n_c).sum(axis=1), -1, 1))

        w = np.maximum(cot * curv, clamp_min)

        # symmetric: edge ib-ic in both directions
        coo_rows.extend([ib, ic])
        coo_cols.extend([ic, ib])
        coo_data.extend([w, w])

    all_rows = np.concatenate(coo_rows)
    all_cols = np.concatenate(coo_cols)
    all_data = np.concatenate(coo_data)

    # Duplicate (row, col) entries are summed automatically by COO → CSC
    W = coo_matrix((all_data, (all_rows, all_cols)), shape=(n, n)).tocsc()

    diag_vals = np.asarray(W.sum(axis=1)).ravel()
    D = sparse_diags(diag_vals, 0, shape=(n, n), format="csc")
    L = D - W

    return L


def solve_tutte_embedding(
    L: csc_matrix,
    boundary_mask: np.ndarray,
    boundary_order: np.ndarray,
) -> np.ndarray:
    """Solve Tutte embedding: pin boundary to unit circle, solve interior.

    Args:
        L: (M, M) Laplacian matrix.
        boundary_mask: (M,) bool array of boundary vertices.
        boundary_order: 1-D int array of boundary vertex indices in order.

    Returns:
        uv: (M, 2) UV coordinates.
    """
    n = L.shape[0]
    interior_mask = ~boundary_mask

    n_bnd = len(boundary_order)
    n_int = int(interior_mask.sum())

    # Pin boundary to unit circle
    angles = np.linspace(0, 2 * np.pi, n_bnd, endpoint=False)
    uv_boundary = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    uv = np.zeros((n, 2), dtype=np.float64)
    uv[boundary_order] = uv_boundary

    if n_int == 0:
        return uv

    # Partition L into interior (I) and boundary (B) blocks.
    # Use CSR row-slicing then CSC column-slicing to avoid dense intermediates.
    int_idx = np.where(interior_mask)[0]
    bnd_idx = np.where(boundary_mask)[0]

    L_csr = L.tocsr()
    L_II = L_csr[int_idx][:, int_idx].tocsc()
    L_IB = L_csr[int_idx][:, bnd_idx].tocsc()

    # Solve L_II @ uv_I = -L_IB @ uv_B
    rhs = -L_IB @ uv[bnd_idx]

    try:
        uv_int = np.column_stack([spsolve(L_II, rhs[:, 0]), spsolve(L_II, rhs[:, 1])])
    except Exception:
        res_u = lsqr(L_II, rhs[:, 0])
        res_v = lsqr(L_II, rhs[:, 1])
        uv_int = np.column_stack([res_u[0], res_v[0]])

    uv[int_idx] = uv_int
    return uv


def compute_uv_coords(
    mask: np.ndarray,
    normals: np.ndarray,
    subsample: int = 1,
    clamp_min: float = 1e-6,
    max_vertices: int = _MAX_VERTICES,
) -> np.ndarray:
    """Compute UV coordinates via Laplacian Tutte embedding.

    If the number of foreground pixels exceeds *max_vertices*, the subsample
    factor is increased automatically and the UV coordinates are interpolated
    back to every foreground pixel.

    Args:
        mask: Binary mask (H, W).
        normals: Surface normals (H, W, 3).
        subsample: Vertex subsampling factor (may be increased automatically).
        clamp_min: Minimum cotangent weight.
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

    # Compute cotangent Laplacian
    L = compute_cotangent_weights(points, tri.simplices, normals_at_verts, clamp_min)

    # Find and order boundary
    boundary_mask_arr, boundary_order = find_boundary_vertices(tri, len(points))

    if boundary_mask_arr.sum() < 3:
        return uv_out

    # Solve Tutte embedding
    uv = solve_tutte_embedding(L, boundary_mask_arr, boundary_order)

    # Normalize to [0, 1]
    uv_min = uv.min(axis=0)
    uv_max = uv.max(axis=0)
    uv_range = uv_max - uv_min
    uv_range = np.where(uv_range > 0, uv_range, 1.0)
    uv = (uv - uv_min) / uv_range

    if not need_interpolation:
        # Direct scatter — every foreground pixel was a mesh vertex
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
