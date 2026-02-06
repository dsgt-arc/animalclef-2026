"""UV texture extraction from Fauna outputs."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def render_uv_positions(
    ctx,
    mesh,
    resolution: tuple[int, int] = (512, 512),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render 3D positions in UV space.

    This uses Fauna's approach of rasterizing the mesh in UV space
    to get a mapping from UV pixels to 3D surface positions.

    Args:
        ctx: nvdiffrast CUDA context.
        mesh: Fauna mesh with v_pos, v_tex, t_pos_idx, t_tex_idx.
        resolution: UV texture resolution.

    Returns:
        Tuple of (positions, mask):
            - positions: 3D positions at each UV pixel [1, H, W, 3]
            - mask: Valid pixel mask [1, H, W, 1]
    """
    import nvdiffrast.torch as dr

    # Transform UV coords to clip space: [0,1] -> [-1,1]
    uv_clip = mesh.v_tex * 2.0 - 1.0

    # Pad to homogeneous coordinates (x, y, 0, 1)
    uv_clip4 = torch.cat(
        [
            uv_clip,
            torch.zeros_like(uv_clip[..., 0:1]),
            torch.ones_like(uv_clip[..., 0:1]),
        ],
        dim=-1,
    )

    # Rasterize in UV space
    rast, _ = dr.rasterize(ctx, uv_clip4, mesh.t_tex_idx[0].int(), resolution)

    # Interpolate 3D vertex positions onto UV grid
    gb_pos, _ = dr.interpolate(mesh.v_pos.contiguous(), rast, mesh.t_pos_idx[0].int())

    # Valid pixel mask
    mask = (rast[..., -1:] > 0).float()

    return gb_pos, mask


def positions_to_cylindrical_uv(
    positions: torch.Tensor,
    v_min: torch.Tensor,
    v_max: torch.Tensor,
) -> torch.Tensor:
    """Map 3D positions to cylindrical UV coordinates.

    Inverse of the cylindrical projection used in extract_dense_uv_texture():
        theta = atan2(z - center_z, x - center_x)
        u = (theta / 2π) mod 1
        v = clamp((y - y_min) / extent_y, 0, 1)

    Args:
        positions: 3D positions [N, 3] (x, y, z).
        v_min: Mesh bounding box minimum [3].
        v_max: Mesh bounding box maximum [3].

    Returns:
        UV coordinates [N, 2] in [0, 1].
    """
    center = (v_min + v_max) / 2
    extent_y = v_max[1] - v_min[1]

    # Angle around Y axis
    theta = torch.atan2(
        positions[:, 2] - center[2],
        positions[:, 0] - center[0],
    )  # [-π, π]

    u = (theta / (2 * math.pi)) % 1.0
    v = ((positions[:, 1] - v_min[1]) / (extent_y + 1e-8)).clamp(0, 1)

    return torch.stack([u, v], dim=-1)  # [N, 2]


def project_image_to_uv(
    image: torch.Tensor,
    mesh,
    mvp: torch.Tensor,
    ctx,
    uv_resolution: tuple[int, int] = (512, 512),
    image_resolution: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project source image colors onto UV texture space.

    This works by:
    1. Rasterizing the mesh in screen space to get pixel->face mapping
    2. For each visible pixel, computing its UV coordinates
    3. Sampling the source image and scattering to UV space

    Args:
        image: Source image [1, 3, H, W].
        mesh: Fauna mesh.
        mvp: Model-view-projection matrix [1, 4, 4].
        ctx: nvdiffrast CUDA context.
        uv_resolution: UV texture resolution.
        image_resolution: Source image resolution.

    Returns:
        Tuple of (uv_texture, visibility, face_ids):
            - uv_texture: Projected texture [1, H, W, 3]
            - visibility: Visibility mask [1, H, W, 1]
            - face_ids: Face IDs at each screen pixel [1, H, W]
    """
    import nvdiffrast.torch as dr

    device = image.device

    # 1. Transform vertices to clip space
    v_pos = mesh.v_pos  # [B, V, 3]
    ones = torch.ones_like(v_pos[..., :1])
    v_pos_h = torch.cat([v_pos, ones], dim=-1)  # [B, V, 4]

    # Apply MVP transform (must be float32 for nvdiffrast)
    v_clip = torch.bmm(v_pos_h, mvp.transpose(-1, -2)).float()  # [B, V, 4]

    # 2. Rasterize in screen space
    rast, _ = dr.rasterize(ctx, v_clip, mesh.t_pos_idx[0].int(), image_resolution)

    # Face IDs (0 = background)
    face_ids = rast[..., -1]  # [1, H, W]

    # 3. Interpolate UV coordinates
    uv_interp, _ = dr.interpolate(
        mesh.v_tex.contiguous(), rast, mesh.t_tex_idx[0].int()
    )  # [1, H, W, 2]

    # 4. Create UV texture by scattering
    uv_texture = torch.zeros(1, *uv_resolution, 3, device=device)
    uv_counts = torch.zeros(1, *uv_resolution, 1, device=device)

    # Get visible pixels
    visible = face_ids > 0  # [1, H, W]

    if visible.any():
        # Get UV coordinates of visible pixels
        uv_coords = uv_interp[visible]  # [N, 2]

        # Convert UV to pixel indices: uv_coords is [u, v], uv_resolution is (H, W)
        uv_h, uv_w = uv_resolution
        u_px = (uv_coords[:, 0] * uv_w).long().clamp(0, uv_w - 1)
        v_px = (uv_coords[:, 1] * uv_h).long().clamp(0, uv_h - 1)

        # Sample source image at visible screen pixels
        # Image is [1, 3, H, W], need to sample at visible positions
        y_coords, x_coords = torch.where(visible[0])
        colors = image[0, :, y_coords, x_coords].T  # [N, 3]

        # Scatter to UV texture (vectorized)
        flat_idx = v_px * uv_w + u_px  # [N]
        uv_texture_flat = uv_texture.view(1, -1, 3)  # [1, H*W, 3]
        uv_counts_flat = uv_counts.view(1, -1, 1)  # [1, H*W, 1]
        idx_3 = flat_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, 3)  # [1, N, 3]
        idx_1 = flat_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, 1)  # [1, N, 1]
        uv_texture_flat.scatter_add_(1, idx_3, colors.unsqueeze(0))
        uv_counts_flat.scatter_add_(
            1, idx_1, torch.ones_like(idx_1, dtype=uv_counts.dtype)
        )

    # Average where multiple pixels map to same UV location
    uv_texture = uv_texture / (uv_counts + 1e-8)

    # Visibility mask
    visibility = (uv_counts > 0).float()

    return uv_texture, visibility, face_ids


def extract_uv_texture(
    image: torch.Tensor,
    outputs: dict[str, Any],
    ctx,
    uv_resolution: tuple[int, int] = (512, 512),
    use_mlp_fallback: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract UV texture from image using Fauna outputs.

    Args:
        image: Source image [1, 3, H, W].
        outputs: Fauna inference outputs.
        ctx: nvdiffrast CUDA context.
        uv_resolution: UV texture resolution.
        use_mlp_fallback: Whether to use Fauna's texture MLP for missing regions.

    Returns:
        Dictionary containing:
            - uv_texture: Projected UV texture [1, H, W, 3]
            - visibility: Per-pixel visibility [1, H, W, 1]
            - uv_positions: 3D positions at UV pixels [1, H, W, 3]
            - face_ids: Face IDs at screen pixels [1, H, W]
    """
    mesh = outputs["shape"]
    mvp = outputs["mvp"]

    # Get image resolution
    _, _, h, w = image.shape
    image_resolution = (h, w)

    # Project image colors to UV space
    uv_texture, visibility, face_ids = project_image_to_uv(
        image, mesh, mvp, ctx, uv_resolution, image_resolution
    )

    # Get UV positions for MLP fallback
    uv_positions, uv_mask = render_uv_positions(ctx, mesh, uv_resolution)

    # Fill missing regions with MLP if requested
    if use_mlp_fallback and outputs.get("texture_pred") is not None:
        missing = (visibility < 0.5) & (uv_mask > 0.5)
        missing = missing.squeeze(
            -1
        )  # [1, H, W] for boolean indexing on [1, H, W, C] tensors
        if missing.any():
            texture_pred = outputs["texture_pred"]
            im_features = outputs.get("im_features")

            # Sample MLP at missing positions (no_grad to avoid gradient accumulation)
            missing_pos = uv_positions[missing]  # [N, 3]
            with torch.no_grad():
                mlp_colors = texture_pred.sample(
                    missing_pos.unsqueeze(0), feat=im_features
                )

            # mlp_colors is [B, N, C] where C includes kd (3), ks (3), normal (3)
            # We want just the diffuse color (first 3 channels)
            kd = mlp_colors[0, :, :3]  # [N, 3]

            # Fill in missing pixels
            uv_texture[missing] = kd

    return {
        "uv_texture": uv_texture,
        "visibility": visibility,
        "uv_positions": uv_positions,
        "uv_mask": uv_mask,
        "face_ids": face_ids,
    }


def extract_hybrid_uv_texture(
    image: torch.Tensor,
    outputs: dict[str, Any],
    ctx,
    uv_resolution: tuple[int, int] = (512, 512),
    use_mlp_fallback: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract UV texture by projecting real image pixels into cylindrical UV space.

    Unlike extract_uv_texture() which maps to DMTet's fragmented atlas, this
    projects visible screen pixels into a dense cylindrical UV layout, giving
    real photo colors in a continuous coordinate system. Non-visible regions
    are filled with MLP predictions (same as extract_dense_uv_texture).

    Algorithm:
        1. Screen-space rasterize mesh → face_ids per pixel
        2. Interpolate 3D positions at each visible screen pixel
        3. Map 3D positions → cylindrical UV via positions_to_cylindrical_uv()
        4. Scatter image colors to cylindrical UV texture
        5. MLP fallback for non-visible regions

    Args:
        image: Source image [1, 3, H, W].
        outputs: Fauna inference outputs.
        ctx: nvdiffrast CUDA context.
        uv_resolution: UV texture resolution (H, W).
        use_mlp_fallback: Whether to fill non-visible regions with MLP.

    Returns:
        Dictionary containing:
            - uv_texture: Hybrid UV texture [1, H, W, 3]
            - visibility: Per-pixel visibility from real pixels [1, H, W, 1]
            - face_ids: Face IDs at screen pixels [1, H, W]
    """
    import nvdiffrast.torch as dr

    mesh = outputs["shape"]
    mvp = outputs["mvp"]
    device = image.device

    _, _, img_h, img_w = image.shape
    uv_h, uv_w = uv_resolution

    # --- Mesh bounding box (needed for cylindrical mapping) ---
    v_pos = mesh.v_pos[0]  # [V, 3]
    v_min = v_pos.min(dim=0)[0]
    v_max = v_pos.max(dim=0)[0]

    # --- 1. Screen-space rasterization ---
    ones = torch.ones_like(mesh.v_pos[..., :1])
    v_pos_h = torch.cat([mesh.v_pos, ones], dim=-1)
    v_clip = torch.bmm(v_pos_h, mvp.transpose(-1, -2)).float()

    rast, _ = dr.rasterize(ctx, v_clip, mesh.t_pos_idx[0].int(), (img_h, img_w))
    face_ids = rast[..., -1]  # [1, H, W]

    # --- 2. Interpolate 3D positions at visible screen pixels ---
    pos_interp, _ = dr.interpolate(
        mesh.v_pos.contiguous(), rast, mesh.t_pos_idx[0].int()
    )  # [1, H, W, 3]

    visible = face_ids > 0  # [1, H, W]

    # --- 3-4. Map visible positions → cylindrical UV, scatter image colors ---
    uv_texture = torch.zeros(1, uv_h, uv_w, 3, device=device)
    uv_counts = torch.zeros(1, uv_h, uv_w, 1, device=device)

    if visible.any():
        # 3D positions of visible pixels
        visible_pos = pos_interp[visible]  # [N, 3]

        # Map to cylindrical UV
        cyl_uv = positions_to_cylindrical_uv(visible_pos, v_min, v_max)  # [N, 2]

        # Convert UV to pixel indices
        u_px = (cyl_uv[:, 0] * uv_w).long().clamp(0, uv_w - 1)
        v_px = (cyl_uv[:, 1] * uv_h).long().clamp(0, uv_h - 1)

        # Sample source image at visible screen pixels
        y_coords, x_coords = torch.where(visible[0])
        colors = image[0, :, y_coords, x_coords].T  # [N, 3]

        # Scatter to UV texture (vectorized)
        flat_idx = v_px * uv_w + u_px
        uv_texture_flat = uv_texture.view(1, -1, 3)
        uv_counts_flat = uv_counts.view(1, -1, 1)
        idx_3 = flat_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, 3)
        idx_1 = flat_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, 1)
        uv_texture_flat.scatter_add_(1, idx_3, colors.unsqueeze(0))
        uv_counts_flat.scatter_add_(
            1, idx_1, torch.ones_like(idx_1, dtype=uv_counts.dtype)
        )

    # Average where multiple pixels map to same UV location
    uv_texture = uv_texture / (uv_counts + 1e-8)
    visibility = (uv_counts > 0).float()

    # --- 5. MLP fallback for non-visible regions ---
    if use_mlp_fallback and outputs.get("texture_pred") is not None:
        texture_pred = outputs["texture_pred"]
        im_features = outputs.get("im_features")

        # Use same cylindrical projection + KNN as extract_dense_uv_texture
        u = torch.linspace(0, 1, uv_w, device=device)
        v = torch.linspace(0, 1, uv_h, device=device)
        uu, vv = torch.meshgrid(u, v, indexing="xy")

        center = (v_min + v_max) / 2
        extent = v_max - v_min
        radius = max(extent[0].item(), extent[2].item()) * 0.6

        theta = uu * 2 * math.pi
        cylinder_x = center[0] + radius * torch.cos(theta)
        cylinder_z = center[2] + radius * torch.sin(theta)
        cylinder_y = v_min[1] + vv * extent[1]
        cylinder_pts = torch.stack([cylinder_x, cylinder_y, cylinder_z], dim=-1)
        cylinder_flat = cylinder_pts.reshape(-1, 3)

        # KNN to mesh vertices
        chunk_size = 1024
        n_pixels = cylinder_flat.shape[0]
        nearest_idx = torch.zeros(n_pixels, dtype=torch.long, device=device)
        for i in range(0, n_pixels, chunk_size):
            end = min(i + chunk_size, n_pixels)
            dists = torch.cdist(cylinder_flat[i:end], v_pos)
            nearest_idx[i:end] = dists.argmin(dim=1)

        surface_pts = v_pos[nearest_idx].reshape(1, -1, 3)

        # Only sample MLP at non-visible UV pixels
        missing = (visibility < 0.5).view(-1)  # [H*W]
        if missing.any():
            missing_pts = surface_pts[0, missing].unsqueeze(0)  # [1, M, 3]
            with torch.no_grad():
                mlp_colors = texture_pred.sample(missing_pts, feat=im_features)
            kd = mlp_colors[0, :, :3]  # [M, 3]

            # Fill missing pixels
            uv_flat = uv_texture.view(-1, 3)
            uv_flat[missing] = kd
            uv_texture = uv_flat.view(1, uv_h, uv_w, 3)

    return {
        "uv_texture": uv_texture,
        "visibility": visibility,
        "face_ids": face_ids,
    }


def save_uv_texture(
    uv_texture: torch.Tensor,
    output_path: str | Path,
):
    """Save UV texture to image file.

    Args:
        uv_texture: UV texture [1, H, W, 3] in [0, 1].
        output_path: Path to save image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img = uv_texture[0].detach().clamp(0, 1).cpu().numpy()
    img = (img * 255).astype(np.uint8)

    Image.fromarray(img).save(output_path)


def save_visibility_mask(
    visibility: torch.Tensor,
    output_path: str | Path,
):
    """Save visibility mask to image file.

    Args:
        visibility: Visibility mask [1, H, W, 1].
        output_path: Path to save image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mask = visibility[0, :, :, 0].detach().cpu().numpy()
    mask = (mask * 255).astype(np.uint8)

    Image.fromarray(mask).save(output_path)


def extract_dense_uv_texture(
    outputs: dict[str, Any],
    uv_resolution: tuple[int, int] = (512, 512),
) -> dict[str, torch.Tensor]:
    """Extract dense UV texture using cylindrical projection + MLP sampling.

    This creates a dense UV layout by:
    1. Mapping UV coords to cylindrical 3D coordinates around the mesh
    2. Finding nearest mesh surface points (via KNN to vertices)
    3. Sampling texture MLP at those positions

    Unlike extract_uv_texture() which uses DMTet's sparse atlas, this produces
    a fully dense texture suitable for visualization and stitching.

    Args:
        outputs: Fauna inference outputs containing shape, texture_pred, im_features.
        uv_resolution: UV texture resolution (H, W).

    Returns:
        Dictionary containing:
            - uv_texture: Dense UV texture [1, H, W, 3]
            - uv_mask: Valid pixel mask [1, H, W, 1]
            - surface_points: 3D positions sampled [1, H, W, 3]
    """
    mesh = outputs["shape"]
    texture_pred = outputs["texture_pred"]
    im_features = outputs.get("im_features")

    device = mesh.v_pos.device
    uv_h, uv_w = uv_resolution

    # Create dense UV grid
    u = torch.linspace(0, 1, uv_w, device=device)
    v = torch.linspace(0, 1, uv_h, device=device)
    uu, vv = torch.meshgrid(u, v, indexing="xy")  # [H, W] each

    # Get mesh bounding box
    v_pos = mesh.v_pos[0]  # [V, 3]
    v_min = v_pos.min(dim=0)[0]  # [3]
    v_max = v_pos.max(dim=0)[0]  # [3]
    center = (v_min + v_max) / 2  # [3]
    extent = v_max - v_min  # [3]

    # Cylindrical projection: UV -> 3D cylinder around mesh
    # u = angle around Y axis (0 to 2π), v = height along Y axis
    theta = uu * 2 * math.pi  # [H, W], angle in radians

    # Cylinder radius: slightly larger than mesh extent in XZ plane
    radius = max(extent[0].item(), extent[2].item()) * 0.6

    # 3D points on cylinder surface
    cylinder_x = center[0] + radius * torch.cos(theta)  # [H, W]
    cylinder_z = center[2] + radius * torch.sin(theta)  # [H, W]
    cylinder_y = v_min[1] + vv * extent[1]  # [H, W]

    cylinder_pts = torch.stack(
        [cylinder_x, cylinder_y, cylinder_z], dim=-1
    )  # [H, W, 3]

    # Project cylinder points to nearest mesh vertex (simple KNN)
    # Reshape for distance computation
    cylinder_flat = cylinder_pts.reshape(-1, 3)  # [H*W, 3]

    # Compute distances to all vertices (memory-efficient chunked approach)
    chunk_size = 1024  # Process in chunks to avoid OOM
    n_pixels = cylinder_flat.shape[0]

    nearest_idx = torch.zeros(n_pixels, dtype=torch.long, device=device)

    for i in range(0, n_pixels, chunk_size):
        end = min(i + chunk_size, n_pixels)
        chunk = cylinder_flat[i:end]  # [chunk, 3]

        # Compute squared distances: [chunk, V]
        dists = torch.cdist(chunk, v_pos)  # [chunk, V]

        # Find nearest vertex for each pixel in chunk
        nearest_idx[i:end] = dists.argmin(dim=1)

    # Get surface points (nearest mesh vertices)
    surface_pts = v_pos[nearest_idx]  # [H*W, 3]
    surface_pts = surface_pts.reshape(uv_h, uv_w, 3)  # [H, W, 3]

    # Sample MLP at surface points (no_grad to avoid gradient accumulation)
    # texture_pred.sample expects [B, N, 3] and returns [B, N, C]
    surface_flat = surface_pts.reshape(1, -1, 3)  # [1, H*W, 3]
    with torch.no_grad():
        mlp_colors = texture_pred.sample(surface_flat, feat=im_features)  # [1, H*W, C]

    # Extract diffuse color (first 3 channels)
    kd = mlp_colors[0, :, :3]  # [H*W, 3]
    kd = kd.reshape(uv_h, uv_w, 3)  # [H, W, 3]

    # All pixels are valid in dense extraction
    uv_mask = torch.ones(1, uv_h, uv_w, 1, device=device)

    return {
        "uv_texture": kd.unsqueeze(0),  # [1, H, W, 3]
        "uv_mask": uv_mask,  # [1, H, W, 1]
        "surface_points": surface_pts.unsqueeze(0),  # [1, H, W, 3]
    }
