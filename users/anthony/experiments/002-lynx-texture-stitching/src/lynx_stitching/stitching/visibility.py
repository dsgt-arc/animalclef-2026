"""Per-pixel visibility computation using nvdiffrast rasterization."""

from pathlib import Path

import numpy as np
import torch


def compute_face_visibility(
    face_ids: torch.Tensor,
    num_faces: int,
) -> torch.Tensor:
    """Compute which faces are visible from rasterization output.

    Args:
        face_ids: Face IDs at each pixel [B, H, W]. 0 = background.
        num_faces: Total number of faces in the mesh.

    Returns:
        Binary mask of visible faces [B, F].
    """
    batch_size = face_ids.shape[0]
    device = face_ids.device

    visibility = torch.zeros(batch_size, num_faces, device=device)

    for b in range(batch_size):
        # Get unique visible face IDs (excluding background)
        visible = face_ids[b].flatten()
        visible = visible[visible > 0] - 1  # Convert to 0-indexed

        if len(visible) > 0:
            unique_faces = torch.unique(visible)
            visibility[b, unique_faces] = 1.0

    return visibility


def compute_uv_visibility(
    face_ids: torch.Tensor,
    mesh,
    ctx,
    uv_resolution: tuple[int, int] = (512, 512),
) -> torch.Tensor:
    """Compute UV-space visibility from screen-space face IDs.

    Maps face visibility to UV pixel coverage by rasterizing visible
    faces in UV space.

    Args:
        face_ids: Face IDs at screen pixels [B, H, W].
        mesh: Fauna mesh with v_tex and t_tex_idx.
        ctx: nvdiffrast CUDA context.
        uv_resolution: UV texture resolution.

    Returns:
        UV visibility mask [B, H, W, 1].
    """
    import nvdiffrast.torch as dr

    batch_size = face_ids.shape[0]
    device = face_ids.device

    # Get visible face indices
    num_faces = mesh.t_tex_idx.shape[1]
    face_visibility = compute_face_visibility(face_ids, num_faces)  # [B, F]

    # Transform UV coords to clip space
    uv_clip = mesh.v_tex * 2.0 - 1.0
    uv_clip4 = torch.cat(
        [
            uv_clip,
            torch.zeros_like(uv_clip[..., 0:1]),
            torch.ones_like(uv_clip[..., 0:1]),
        ],
        dim=-1,
    )

    # Rasterize all faces in UV space
    rast_uv, _ = dr.rasterize(ctx, uv_clip4, mesh.t_tex_idx[0].int(), uv_resolution)

    # Get face IDs at UV pixels
    uv_face_ids = rast_uv[..., -1]  # [1, H, W]

    # Mark UV pixels as visible if their face is visible
    uv_visibility = torch.zeros(batch_size, *uv_resolution, 1, device=device)

    for b in range(batch_size):
        # For each UV pixel, check if its face is visible
        valid_uv = uv_face_ids[0] > 0  # UV pixels with valid faces
        face_indices = (uv_face_ids[0][valid_uv] - 1).long()  # 0-indexed

        # Check visibility of those faces
        vis = face_visibility[b, face_indices]

        # Scatter back to UV grid
        uv_visibility[b, :, :, 0][valid_uv] = vis

    return uv_visibility


def aggregate_visibility(
    visibility_maps: list[torch.Tensor],
) -> torch.Tensor:
    """Aggregate visibility across multiple views.

    Args:
        visibility_maps: List of visibility masks [B, H, W, 1].

    Returns:
        Combined visibility mask [B, H, W, 1] (1 if visible in any view).
    """
    combined = visibility_maps[0].clone()
    for vis in visibility_maps[1:]:
        combined = torch.maximum(combined, vis)
    return combined


def compute_coverage(visibility: torch.Tensor, uv_mask: torch.Tensor) -> float:
    """Compute fraction of valid UV pixels that are covered.

    Args:
        visibility: Visibility mask [B, H, W, 1].
        uv_mask: Valid UV pixel mask [B, H, W, 1].

    Returns:
        Coverage fraction in [0, 1].
    """
    valid_pixels = uv_mask.sum().item()
    if valid_pixels == 0:
        return 0.0

    covered_pixels = (visibility * uv_mask).sum().item()
    return covered_pixels / valid_pixels


def save_visibility(
    visibility: torch.Tensor,
    output_path: str | Path,
):
    """Save visibility mask to image file.

    Args:
        visibility: Visibility mask [B, H, W, 1].
        output_path: Path to save image.
    """
    from PIL import Image

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mask = visibility[0, :, :, 0].cpu().numpy()
    mask = (mask * 255).astype(np.uint8)

    Image.fromarray(mask).save(output_path)
