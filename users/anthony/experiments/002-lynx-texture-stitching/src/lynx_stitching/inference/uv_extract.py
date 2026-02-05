"""UV texture extraction from Fauna outputs."""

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

    # Apply MVP transform
    v_clip = torch.bmm(v_pos_h, mvp.transpose(-1, -2))  # [B, V, 4]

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

            # Sample MLP at missing positions
            missing_pos = uv_positions[missing]  # [N, 3]
            mlp_colors = texture_pred.sample(missing_pos.unsqueeze(0), feat=im_features)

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
