# Design: Laplacian UV Unwrapping via Sparse Linear Solve

Replace the per-image MLP optimization (400 epochs SGD, ~20s/image) with a
direct sparse linear system solve (~<1s/image).

## Motivation

The current `UVTrainer` in `uv_network.py` learns pixel→UV mappings by minimizing
an isometry loss through gradient descent. This is expensive because:

- Each image trains an independent 6-layer MLP for 400 epochs
- 2,080 images × ~20s = ~12 hours on a single GPU
- The 4-hour SLURM time limit means the job needs multiple resubmissions
- The MLP is redundant: it learns spatial relationships that a mesh already encodes

The core problem — finding a smooth, locally-isometric map from a curved surface
to a flat plane — has direct solutions from discrete differential geometry.

## Method

### Step 1: Triangulate masked pixels

Construct a Delaunay triangulation on the (y, x) coordinates of all masked
(foreground) pixels. This is already available via `scipy.spatial.Delaunay`,
which is imported in `unwrap.py`.

```python
from scipy.spatial import Delaunay

mask_y, mask_x = np.where(mask)
points = np.stack([mask_x, mask_y], axis=1).astype(np.float64)
tri = Delaunay(points)
```

The triangulation gives us mesh connectivity (which pixels are neighbors) and
triangle geometry for free.

### Step 2: Compute edge weights from surface normals

For each edge (i, j) in the triangulation, compute a weight that reflects the
surface distance between the two pixels. The current isometry loss already
contains the right formula (`uv_network.py:186-189`):

```python
normal_dot = normals[i] · normals[j]
curvature_factor = 1.0 + 0.5 * (1.0 - clamp(normal_dot, -1, 1))
surface_dist = pixel_dist * curvature_factor
```

Two options for the Laplacian weights:

**Option A — Inverse surface distance (simpler):**
```python
w_ij = 1.0 / surface_dist
```

**Option B — Cotangent weights (more geometrically faithful):**

For each edge (i, j) shared by triangles with opposite vertices k and l,
the cotangent weight is:

```
w_ij = (cot(α_k) + cot(α_l)) / 2
```

where α_k is the angle at vertex k in triangle (i, j, k). Scale these by the
curvature factor to incorporate the normal information:

```python
w_ij = cot_weight_ij / curvature_factor
```

Cotangent weights produce conformal (angle-preserving) maps, which are generally
better for texture mapping than distance-based weights.

### Step 3: Build the Laplacian matrix

Assemble the weighted graph Laplacian as a sparse matrix:

```python
from scipy.sparse import lil_matrix

n = len(points)
L = lil_matrix((n, n), dtype=np.float64)

for each edge (i, j) with weight w:
    L[i, j] -= w
    L[j, i] -= w
    L[i, i] += w
    L[j, j] += w

L = L.tocsc()
```

### Step 4: Solve for UV coordinates

Pin boundary vertices to fix the solution (the Laplacian has a null space).
The simplest approach is Tutte embedding: fix boundary vertices to a convex
polygon, then solve for interior vertices.

```python
from scipy.sparse.linalg import spsolve

# Identify boundary vertices (edges with only one adjacent triangle)
boundary = find_boundary_vertices(tri)

# Fix boundary to a circle or rectangle
theta = np.linspace(0, 2*np.pi, len(boundary), endpoint=False)
boundary_uv = np.stack([np.cos(theta), np.sin(theta)], axis=1)

# Partition L into interior/boundary blocks and solve
# L_ii @ uv_interior = -L_ib @ uv_boundary
interior = ~boundary_mask
L_ii = L[interior][:, interior]
L_ib = L[interior][:, boundary]

rhs_u = -L_ib @ boundary_uv[:, 0]
rhs_v = -L_ib @ boundary_uv[:, 1]

uv = np.zeros((n, 2))
uv[boundary, :] = boundary_uv
uv[interior, 0] = spsolve(L_ii, rhs_u)
uv[interior, 1] = spsolve(L_ii, rhs_v)
```

This is a single sparse linear system solve per coordinate — milliseconds for
typical image sizes.

### Step 5: Unwrap texture (unchanged)

Feed the UV coordinates into the existing `interpolate_colors()` from `unwrap.py`.
No changes needed downstream.

## Alternative: Least Squares Conformal Maps (LSCM)

If Tutte embedding produces too much area distortion (it guarantees bijectivity
but not isometry), LSCM is the next step:

1. Pin only 2 vertices (not the full boundary)
2. Minimize the conformal energy: `E = ∫ |∂f/∂x + i·∂f/∂y|² dA`
3. This reduces to a sparse least-squares problem solvable with `scipy.sparse.linalg.lsqr`

LSCM preserves angles everywhere and is the standard in mesh parameterization.
Libraries like `libigl` (`pip install libigl`) provide this as a one-liner:
`igl.lscm(V, F, b, bc)`.

## Comparison to Current Approach

| | MLP (current) | Laplacian solve (proposed) |
|---|---|---|
| Per-image time | ~20s (400 epochs SGD) | <1s (sparse solve) |
| Total for 2,080 images | ~12 hours | ~30 minutes |
| GPU required | Yes | No (CPU-only) |
| Bijectivity guarantee | No | Yes (Tutte) |
| Angle preservation | Approximate (isometry loss) | Exact (LSCM) |
| Dependencies | torch | scipy (already used) |
| Hyperparameters | LR, epochs, batch size, Fourier L, layers, hidden dim, clip threshold | Weight function choice |

## Implementation Plan

1. Add `unwrapping/laplacian_uv.py` with:
   - `build_mesh(mask) → points, triangles`
   - `compute_weights(triangles, points, normals) → sparse weights`
   - `solve_uv(points, triangles, weights) → uv_coords`
2. Add `scripts/unwrap_laplacian.py` that replaces `train_uv.py`
3. Create new sbatch job `jobs/unwrap_laplacian.sbatch` (CPU-only, no GPU needed)
4. Run evaluation with the same `evaluate.py` — compare mAP against both
   baseline and MLP-unwrapped results

## Risks

- **Boundary parameterization**: Fixing boundary to a circle may distort
  elongated seals. Could use natural boundary (free boundary LSCM) instead.
- **Mesh quality**: Delaunay on pixel coordinates produces many thin triangles
  at the mask boundary. May need to subsample interior pixels or use a regular
  grid triangulation.
- **Normal noise**: Metric3Dv2 normals on low-contrast seal images may be noisy,
  producing noisy weights. Could smooth normals before computing weights.
- **Disconnected components**: If the mask has holes, the mesh may have multiple
  connected components requiring separate solves.

## Implementation Notes

Issues encountered during initial implementation:

1. **Memory blowup at full resolution (subsample=1)**: A 1455×2048 image has
   ~1.27M foreground pixels. Delaunay triangulation on all of them creates a
   1.27M-vertex mesh. The sparse Laplacian sub-matrix extraction
   (`L[np.ix_(int_idx, int_idx)]`) tried to allocate a dense (1.27M × 1.27M)
   intermediate array (5.85 TiB), causing `MemoryError`.

   **Fix**: Auto-subsample to a configurable `max_vertices` budget (default
   30,000). The UV is solved on the coarse mesh, then interpolated back to all
   foreground pixels via `LinearNDInterpolator` (with nearest-neighbour fallback
   for pixels outside the convex hull).

2. **Sparse matrix indexing**: `L[np.ix_(rows, cols)]` on a CSC matrix can
   create dense intermediates for large index arrays. Replaced with chained
   CSR row-slicing then column-slicing: `L.tocsr()[rows][:, cols].tocsc()`.

3. **COO assembly vs lil_matrix loops**: The original `compute_cotangent_weights`
   used a Python for-loop over every triangle edge to fill a `lil_matrix`. This
   is O(T) Python iterations. Replaced with fully vectorized COO construction —
   all row/col/data arrays are built with numpy concatenation, then
   `coo_matrix(...).tocsc()` sums duplicate entries automatically.

4. **Home directory quota on PACE**: `uv run` creates a `.venv` in the project
   directory by default. On PACE, the home filesystem has a quota (~10 GB) that
   is too small for torch. The sbatch script sets
   `UV_PROJECT_ENVIRONMENT=$TMPDIR/...` to use node-local scratch. For
   interactive testing, use the shared scratch venv with
   `UV_PROJECT_ENVIRONMENT=/path/to/scratch/.venv`.

## References

- Floater, M.S. "Parametrization and smooth approximation of surface
  triangulations" (1997) — Tutte embedding with mean value weights
- Lévy, B. et al. "Least Squares Conformal Maps for Automatic Texture Atlas
  Generation" (2002) — LSCM
- Pinkall, U. & Polthier, K. "Computing Discrete Minimal Surfaces and Their
  Conjugates" (1993) — Cotangent Laplacian
