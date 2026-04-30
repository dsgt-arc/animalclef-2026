"""Render per-vertex colors back into the canonical UV chart.

Fauna's mesh ships with both 3D-vertex (``v_pos`` / ``t_pos_idx``) and UV-vertex
(``v_tex`` / ``t_tex_idx``) arrays. The two index spaces are linked face-by-face
in matching corner order: the face ``i`` corner ``c`` in 3D corresponds to the
face ``i`` corner ``c`` in UV. UV seams are expressed by one 3D vertex being
referenced by multiple UV vertices.

To render per-3D-vertex colors into UV space:

1. Splat colors onto UV-vertex slots via the face-correspondence table.
2. Build a flat-plane clip-space transform from UVs (``u, v ∈ [0, 1]``) so each
   UV-vertex sits at NDC ``(u·2 − 1, −(v·2 − 1), 0, 1)``.
3. Rasterize at the requested resolution and interpolate the per-UV-vertex
   colors back out as a 2D image.
"""

from __future__ import annotations

import torch

from .extract import linear_to_srgb


def _splat_3d_to_uv_colors(
    vertex_colors_3d: torch.Tensor,
    t_pos_idx: torch.Tensor,
    t_tex_idx: torch.Tensor,
    n_uv_vertices: int,
) -> torch.Tensor:
    """For each face corner, copy the 3D-vertex color into the matching UV slot.

    Returns ``[n_uv_vertices, 3]``. UV vertices not referenced by any face stay 0.
    """
    out = torch.zeros(
        n_uv_vertices, 3, device=vertex_colors_3d.device, dtype=vertex_colors_3d.dtype
    )
    pos = t_pos_idx.long()
    tex = t_tex_idx.long()
    # Last writer wins; entries that map to the same UV vertex agree by
    # construction (no UV seam separates a single 3D vertex from itself).
    for corner in range(3):
        out[tex[:, corner]] = vertex_colors_3d[pos[:, corner]]
    return out


@torch.no_grad()
def render_vertex_colors_to_uv(
    vertex_colors_3d: torch.Tensor,
    t_pos_idx: torch.Tensor,
    v_tex: torch.Tensor,
    t_tex_idx: torch.Tensor,
    ctx,
    resolution: int = 512,
    apply_srgb: bool = True,
) -> torch.Tensor:
    """Rasterize per-3D-vertex colors into the mesh's UV chart.

    Args:
        vertex_colors_3d: ``[V_pos, 3]`` linear-RGB colors.
        t_pos_idx: ``[F, 3]`` 3D face indices.
        v_tex: ``[V_tex, 2]`` UV coordinates in ``[0, 1]``.
        t_tex_idx: ``[F, 3]`` UV face indices, same corner ordering as ``t_pos_idx``.
        ctx: nvdiffrast CUDA context.
        resolution: Output UV image side length.
        apply_srgb: If True, convert linear → sRGB before returning. Set False to
            keep linear-space output for further processing.

    Returns:
        ``[resolution, resolution, 3]`` float tensor in ``[0, 1]``. Pixels outside
        the UV chart are 0.
    """
    import nvdiffrast.torch as dr

    n_uv = int(v_tex.shape[0])

    uv_colors = _splat_3d_to_uv_colors(vertex_colors_3d, t_pos_idx, t_tex_idx, n_uv)

    # Build clip-space coords from UVs. Y is flipped so row 0 of the resulting
    # image corresponds to v=1 (top of the chart), matching PIL convention.
    u = v_tex[:, 0]
    v = v_tex[:, 1]
    clip = (
        torch.stack(
            [
                u * 2.0 - 1.0,
                -(v * 2.0 - 1.0),
                torch.zeros_like(u),
                torch.ones_like(u),
            ],
            dim=-1,
        )
        .unsqueeze(0)
        .contiguous()
    )  # [1, V_tex, 4]

    faces_int = t_tex_idx.int().contiguous()
    rast, _ = dr.rasterize(ctx, clip, faces_int, (resolution, resolution))

    color_interp, _ = dr.interpolate(
        uv_colors.unsqueeze(0).contiguous(), rast, faces_int
    )  # [1, H, W, 3]
    color = color_interp[0]
    visible = (rast[0, ..., 3:] > 0).float()
    color = color * visible

    if apply_srgb:
        color = linear_to_srgb(color.clamp(0, 1)).clamp(0, 1)

    return color
