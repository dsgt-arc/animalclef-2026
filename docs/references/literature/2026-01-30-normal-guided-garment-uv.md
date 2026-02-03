# Reference: Normal-guided Garment UV Prediction for Human Re-texturing

**Source**: https://openaccess.thecvf.com/content/CVPR2023/papers/Jafarian_Normal-Guided_Garment_UV_Prediction_for_Human_Re-Texturing_CVPR_2023_paper.pdf
**Date Captured**: 2026-01-30
**Type**: paper

## Summary

Jafarian et al. (CVPR 2023, highlight) present a self-supervised method for
predicting geometry-aware UV maps from single images of clothed humans. The UV
mapping preserves isometry with respect to the 3D surface by enforcing a
cross-product constraint between the Jacobian-derived tangent vectors and
predicted surface normals. This is the foundational method adapted by Algasov
et al. (2025) for animal pelage pattern unwrapping in our experiment 001.

## Key Points

- The isometry loss is derived from the **Jacobian of the UV map** computed via
  autograd, not from pairwise point distances.
- Under orthographic projection the 3D tangent vectors f_u, f_v can be
  expressed purely in terms of the 2x2 Jacobian of g and its inverse, avoiding
  the need for explicit 3D reconstruction.
- A **proxy UV loss** (from DensePose) anchors the mapping's frame of reference
  and prevents collapse/ambiguity.
- No public code is available; Algasov et al. also do not release code.

## Relevant Sections

### Problem Setup

Three coordinate spaces are defined:

| Space   | Coords     | Description                    |
|---------|------------|--------------------------------|
| Image   | (x, y)    | Pixel location                 |
| Texture | (u, v)    | Canonical UV coordinates       |
| 3D      | (X, Y, Z) | World-space surface point      |

The UV mapping is:

```
g : (x, y) --> (u, v)       [MLP predicts this]
```

The inverse lifting (texture to 3D) is:

```
f : (u, v) --> (X, Y, Z)    [implicit, never computed directly]
```

### Isometry Constraint (Eq. 1)

An isometric mapping preserves the first fundamental form. The tangent vectors
of f must satisfy:

```
||f_u|| = ||f_v|| = 1
f_u^T f_v = 0
```

where f_u = df/du and f_v = df/dv are partial derivatives of the 3D lifting.

### Cross-Product Normal Constraint (Eq. 2)

The cross product of the tangent vectors equals the surface normal:

```
N_x = f_u(g^{-1}(x)) x f_v(g^{-1}(x))
```

This is the key equation: if the UV map is isometric, then the tangent vectors
f_u and f_v (which span the tangent plane) have unit length and are orthogonal,
so their cross product exactly recovers the surface normal N.

### Isometry Loss (Eq. 3)

The loss minimizes the discrepancy between the cross product of the
Jacobian-derived tangent vectors and the predicted surface normal:

```
L_iso = || f_u(g^{-1}(x)) x f_v(g^{-1}(x)) - N_x ||^2
```

subject to the unit-length and orthogonality constraints from Eq. 1.

### Orthographic Projection Simplification (Eq. 4-5)

Under orthographic projection, the image coordinates (x, y) directly
correspond to the first two world coordinates (X, Y):

```
(x, y) = (X, Y)    [orthographic assumption]
```

Therefore the first two components of f are the inverse of g:

```
f^{1:2}(u, v) = g^{-1}(u, v) = (x, y)
```

This means the 2x2 sub-Jacobian of f w.r.t. (u,v) is simply the **inverse of
the Jacobian of g**:

```
[df^1/du  df^1/dv]       [du/dx  du/dy]^{-1}
[df^2/du  df^2/dv]   =   [dv/dx  dv/dy]
```

i.e., the tangent vector components in x,y come from (nabla_g)^{-1}.

The third component (Z) of f is unknown, but the cross product
f_u x f_v = N gives a system that can be solved: the x,y components of the
tangent vectors are known from (nabla_g)^{-1}, and N is predicted by the
normal estimator. The z-components of f_u and f_v (i.e., dZ/du and dZ/dv) can
be solved from the cross-product equation.

### Computing the Jacobian of g via Autograd

The Jacobian nabla_g is a 2x2 matrix of partial derivatives:

```
nabla_g = [du/dx  du/dy]
          [dv/dx  dv/dy]
```

Since g is an MLP mapping (x,y) --> (u,v), these partial derivatives are
computed via **torch.autograd.grad** with `create_graph=True` to allow
backpropagation through the Jacobian computation. This gives exact analytical
gradients, not finite-difference approximations.

Concretely, for a batch of pixel coordinates x with `requires_grad=True`:

```python
u, v = g(x).unbind(-1)
du_dx = torch.autograd.grad(u.sum(), x, create_graph=True)[0]  # (N, 2)
dv_dx = torch.autograd.grad(v.sum(), x, create_graph=True)[0]  # (N, 2)
# nabla_g[i] = [[du_dx[i,0], du_dx[i,1]],
#               [dv_dx[i,0], dv_dx[i,1]]]
```

The Jacobian inverse (nabla_g)^{-1} then gives the tangent vector x,y
components, and the z-components are solved from the normal cross-product
constraint.

### Proxy Loss (L_prox)

A pre-defined proxy UV map (from DensePose in the human case) provides a
coarse frame of reference:

```
L_prox = || g(x) - u_proxy(x) ||^2
```

This is critical because the isometry constraint has rotational and reflective
ambiguity (an isometric map composed with any rotation is still isometric).
The proxy loss anchors the mapping to a specific orientation and prevents
degenerate solutions like collapse to a line or point.

**Weight**: lambda_prox = 0.2

### Z-Direction Loss (L_z)

Ensures predicted surface normals point toward the camera (positive z):

```
L_z = max(0, -N_z)
```

This prevents the surface from flipping to face away from the viewer.

**Weight**: lambda_z = 0.01

### Temporal Consistency Loss (L_tmp, video only)

For video sequences, encourages consistent UV predictions across frames using
optical flow correspondence.

**Weight**: lambda_tmp = 0.3

### Full Loss

```
L = L_iso + lambda_prox * L_prox + lambda_z * L_z [+ lambda_tmp * L_tmp]
```

### Training Procedure

- **Optimizer**: Adam
- **Learning rate**: 1e-4
- **Batch size**: 2048 pixels per step
- **Per-image training**: Each image gets its own MLP trained from scratch
- **Pretraining**: The paper uses proxy loss to initialize the mapping before
  adding the isometry term (details on epoch split not explicit in original;
  Algasov uses 100 pretrain + 300 main)
- **Scheduler**: Cosine annealing

### Network Architecture

- Input: (x, y, n_x, n_y, n_z) = 5 dims
- Fourier positional encoding with L frequency octaves
- Six dense layers with ReLU activation (Algasov reduces from original)
- Output: (u, v) = 2 dims

### Partial Derivatives Clipping (Algasov Modification)

Algasov et al. add clipping to the partial derivatives to handle singularities
such as sharp changes in gradient direction at body part boundaries (e.g.,
flipper joints on seals). No specific threshold is published. This likely means
clamping the values of nabla_g or (nabla_g)^{-1} to prevent extreme Jacobian
values from destabilizing training.

## Connections

- **Related concepts**: Directly informs
  [docs/concepts/canonical-animal-representation.md](../../concepts/canonical-animal-representation.md)
- **Informs experiments**:
  [users/anthony/experiments/001-unwrapping](../../../users/anthony/experiments/001-unwrapping/proposal.md) -
  The MLP UV network implementation needs to be corrected to use the
  Jacobian-based isometry loss described here.
- **Companion reference**:
  [2026-01-26-unsupervised-pelage-pattern-unwrapping.md](2026-01-26-unsupervised-pelage-pattern-unwrapping.md) -
  Algasov et al. adapts this method for animal re-ID.

## Raw Notes

**Authors**: Yasamin Jafarian, Tuanfeng Y. Wang, Duygu Ceylan, Jimei Yang,
Nathan Carr, Yi Zhou, Hyun Soo Park

**Venue**: CVPR 2023 (Highlight, top 2.5% of submissions)

**Code availability**: No public code released by either Jafarian or Algasov.

**Critical differences between paper and our implementation** (uv_network.py):

| Aspect | Paper (Jafarian) | Our Code |
|--------|-------------------|----------|
| Isometry loss | Jacobian cross-product vs. normal | Pairwise distance ratio variance |
| Jacobian computation | torch.autograd.grad | Not computed at all |
| Proxy loss | DensePose-derived L_prox | None |
| Pretraining | Proxy loss only | Smoothness loss (pushes toward collapse) |
| Learning rate | 1e-4 | 1e-3 (config) but Algasov uses 1e-5 |
| Batch size | 2048 | 32768 |

**Follow-up work**: "Pattern Guided UV Recovery for Realistic Video Garment
Texturing" (2024) proposes a Jacobian-based gradient loss computed via autograd
with an L_{0.5} robust norm to handle seams and folds.

**Key insight for fixing our MLP**: The isometry loss requires computing
nabla_g via autograd, inverting the 2x2 Jacobian, forming the tangent vectors,
taking their cross product, and comparing against the predicted normal. Without
this, the MLP has no geometric signal to learn from. A proxy loss or
initialization is also needed to break symmetry.
