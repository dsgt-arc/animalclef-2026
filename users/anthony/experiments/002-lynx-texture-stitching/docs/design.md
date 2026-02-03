# Technical Design Document

## 1. Overview

This document describes the technical implementation of the lynx texture stitching pipeline, which uses Fauna 3D reconstruction to create composite texture atlases from multiple camera trap images.

### 1.1 Problem Statement

Camera trap images of lynxes capture individuals from varying viewpoints, lighting conditions, and poses. A single image typically shows only a partial view of the animal's distinctive pelage pattern. We aim to aggregate information from multiple observations into a unified texture representation.

### 1.2 Goals

- Extract UV-space textures from individual images using Fauna's 3D reconstruction
- Combine multiple views of the same individual into a composite texture atlas
- Handle occlusions, varying quality, and incomplete coverage gracefully

### 1.3 Constraints

- Fauna expects 256x256 input images with foreground masks
- GPU memory limits batch processing (process one image at a time)
- Mesh topology must be consistent across predictions for UV-space blending

## 2. Data Flow

```
┌─────────────────┐
│   CzechLynx     │
│    Dataset      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Data Prepare   │  Resize to 256x256, generate masks
│  (prepare.py)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Fauna Inference │  3D mesh + pose + texture MLP
│   (fauna.py)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  UV Extraction  │  Project image colors to UV space
│ (uv_extract.py) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Visibility    │  Track which UV pixels are visible
│ (visibility.py) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Quality      │  Compute per-pixel quality weights
│  (quality.py)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Blending     │  Combine views into composite texture
│  (blender.py)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Composite     │
│    Texture      │
└─────────────────┘
```

## 3. Fauna Integration

### 3.1 How `render_uv()` Works

From `vendor/3DAnimals/model/render/render.py:342-360`:

```python
def render_uv(ctx, mesh, resolution, mlp_texture, feat=None):
    # Clip space transform: UV coords from [0,1] to [-1,1]
    uv_clip = mesh.v_tex * 2.0 - 1.0

    # Pad to 4-component homogeneous coords (x, y, 0, 1)
    uv_clip4 = torch.cat((uv_clip, zeros, ones), dim=-1)

    # Rasterize in UV space (not view space!)
    rast, _ = dr.rasterize(ctx, uv_clip4, mesh.t_tex_idx[0].int(), resolution)

    # Interpolate 3D vertex positions onto UV grid
    gb_pos, _ = interpolate(mesh.v_pos, rast, mesh.t_pos_idx[0].int())

    # Sample texture MLP at those 3D positions
    all_tex = mlp_texture.sample(gb_pos, feat=feat)

    return mask, kd, ks, normal
```

**Key insight**: The mesh is rasterized in UV space, giving us a mapping from UV pixels to 3D surface points. We can use this to project source image colors onto UV space.

### 3.2 Mesh Topology

Fauna uses a consistent base mesh (learned quadruped shape) that deforms per image:
- `prior_shape`: Base canonical mesh topology
- `shape`: Per-image deformed mesh (same topology, different vertex positions)
- UV coordinates (`v_tex`) are shared across all predictions

This consistency is critical: we can blend UV textures directly because they use the same parameterization.

### 3.3 Output Format

Fauna inference produces:
- `shape.v_pos`: Vertex positions [B, V, 3]
- `shape.v_tex`: UV coordinates [B, V, 2]
- `shape.t_pos_idx`: Face indices [1, F, 3]
- `texture_pred`: Texture MLP for sampling appearance
- `pose`: 12-parameter pose (rotation + translation)
- `mvp, w2c, campos`: Camera parameters

## 4. UV Projection Algorithm

### 4.1 Forward Projection (3D → UV)

To project source image colors onto UV space:

1. Rasterize the **posed** mesh in screen space to get pixel-to-face mapping
2. For each visible pixel, interpolate barycentric coordinates
3. Look up UV coordinates using barycentrics
4. Sample source image at screen pixel, write to UV location

### 4.2 Implementation

```python
def project_to_uv(image, mesh, mvp, resolution, uv_size):
    # 1. Rasterize mesh in screen space
    v_clip = transform_points(mesh.v_pos, mvp)
    rast, _ = dr.rasterize(ctx, v_clip, mesh.t_pos_idx, resolution)

    # 2. Interpolate UV coordinates
    uv_interp, _ = dr.interpolate(mesh.v_tex, rast, mesh.t_tex_idx)

    # 3. For each visible pixel, scatter to UV texture
    mask = rast[..., -1:] > 0
    uv_coords = uv_interp[mask]  # [N, 2]
    colors = sample_image(image, pixel_coords[mask])  # [N, 3]

    # 4. Scatter to UV texture (with averaging for overlaps)
    uv_texture = scatter_to_grid(colors, uv_coords, uv_size)

    return uv_texture
```

## 5. Visibility Computation

### 5.1 Face ID Rasterization

nvdiffrast provides face IDs in the rasterization output:

```python
rast, _ = dr.rasterize(ctx, v_clip, faces, resolution)
face_ids = rast[..., -1]  # Shape: [B, H, W]
```

Face IDs are 1-indexed (0 = background). We use these to determine which mesh faces are visible from each view.

### 5.2 UV Pixel Visibility

To map face visibility to UV pixels:

1. For each face ID, look up its UV coordinates
2. Rasterize faces in UV space to mark covered pixels
3. Combine visibility masks across views

```python
def compute_uv_visibility(face_ids, mesh, uv_size):
    visible_faces = torch.unique(face_ids[face_ids > 0]) - 1

    # Rasterize visible faces in UV space
    uv_clip = mesh.v_tex * 2.0 - 1.0
    uv_clip4 = pad_to_homogeneous(uv_clip)

    # Create face mask for visible faces only
    face_mask = torch.zeros(mesh.t_tex_idx.shape[1], device=device)
    face_mask[visible_faces] = 1

    # Rasterize with masked faces
    rast_uv, _ = dr.rasterize(ctx, uv_clip4, mesh.t_tex_idx, uv_size)
    visibility = (rast_uv[..., -1] > 0).float()

    return visibility
```

## 6. Quality Weighting

### 6.1 Sharpness (Laplacian Variance)

Measures local texture detail:

```python
def compute_sharpness(texture):
    laplacian = cv2.Laplacian(texture, cv2.CV_64F)
    sharpness = laplacian.var(axis=-1)  # Per-pixel variance
    return normalize(sharpness)
```

Higher variance = sharper texture = better quality.

### 6.2 View Angle

Prefer frontal views (normal facing camera):

```python
def compute_view_angle_weight(normals, view_dir):
    # normals: [H, W, 3], view_dir: [3]
    cos_angle = (normals * view_dir).sum(dim=-1)
    weight = torch.clamp(cos_angle, min=0)  # Ignore backfacing
    return weight
```

### 6.3 Boundary Distance

Avoid mask edges (potential occlusion artifacts):

```python
def compute_boundary_distance(mask):
    # Distance transform from mask boundary
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # Normalize and apply soft falloff
    weight = 1.0 - np.exp(-dist / sigma)
    return weight
```

### 6.4 Combined Weight

```python
weight = (sharpness ** w_sharp) * (view_angle ** w_view) * (boundary ** w_bound)
weight = weight * visibility  # Zero out non-visible pixels
```

## 7. Blending Strategies

### 7.1 Weighted Average (Baseline)

Simple per-pixel weighted average:

```python
def weighted_blend(textures, weights):
    # textures: [N, H, W, 3], weights: [N, H, W]
    weights = weights / (weights.sum(dim=0, keepdim=True) + eps)
    blended = (textures * weights[..., None]).sum(dim=0)
    return blended
```

### 7.2 Poisson Blending (Optional)

For seamless transitions when views have different lighting:

```python
def poisson_blend(textures, weights, visibility):
    # Solve Poisson equation with gradient constraints
    # Preserves gradients while matching absolute values at seams
    pass  # Use cv2.seamlessClone or custom solver
```

### 7.3 MLP Fallback for Missing Regions

For UV pixels never observed in any view:

```python
def fill_missing_with_mlp(composite, coverage, texture_mlp, mesh, feat):
    missing = coverage < min_coverage
    if missing.any():
        # Sample Fauna's texture MLP for missing regions
        mlp_colors = texture_mlp.sample(gb_pos[missing], feat=feat)
        composite[missing] = mlp_colors
    return composite
```

## 8. Error Handling

### 8.1 Fauna Inference Failures

- Some images may fail reconstruction (unusual poses, occlusions)
- Log failures, continue with remaining images
- Require minimum N successful reconstructions per individual

### 8.2 Individuals with Few Views

- Minimum 3 views recommended for meaningful composites
- Fall back to best single-view texture if insufficient views
- Report coverage statistics

### 8.3 Memory Management

- Process one image at a time during inference
- Cache UV textures to disk, load for stitching
- Use float16 for texture storage where possible
