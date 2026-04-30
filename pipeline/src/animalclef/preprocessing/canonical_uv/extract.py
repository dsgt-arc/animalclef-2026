"""High-resolution rasterization → canonical surface texture observations.

Lifted from ``users/anthony/experiments/003-gaussian-texture-fusion/src/gaussian_fusion/extract.py``.
The surfel path keeps each visible source pixel as a colored point on the
canonical 3D surface, avoiding Fauna/DMTet's sparse UV atlas. The legacy
per-vertex accumulation path is retained for diagnostic ``uv_atlas`` mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    return torch.where(
        x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=1e-8) ** (1.0 / 2.4) - 0.055
    )


def _compute_vertex_normals(
    v_pos: torch.Tensor, t_pos_idx: torch.Tensor
) -> torch.Tensor:
    v0 = v_pos[t_pos_idx[:, 0]]
    v1 = v_pos[t_pos_idx[:, 1]]
    v2 = v_pos[t_pos_idx[:, 2]]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=1)
    vertex_normals = torch.zeros_like(v_pos)
    vertex_normals.scatter_add_(0, t_pos_idx[:, 0:1].expand(-1, 3), face_normals)
    vertex_normals.scatter_add_(0, t_pos_idx[:, 1:2].expand(-1, 3), face_normals)
    vertex_normals.scatter_add_(0, t_pos_idx[:, 2:3].expand(-1, 3), face_normals)
    norms = vertex_normals.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return vertex_normals / norms


def _subdivide_once(
    v_pos: torch.Tensor, t_pos_idx: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    V = v_pos.shape[0]
    n_faces = t_pos_idx.shape[0]

    edges_per_face = torch.stack(
        [
            t_pos_idx[:, [0, 1]],
            t_pos_idx[:, [1, 2]],
            t_pos_idx[:, [2, 0]],
        ],
        dim=1,
    )
    edges_flat = edges_per_face.reshape(-1, 2)
    edges_sorted, _ = edges_flat.sort(dim=1)
    unique_edges, inverse = torch.unique(edges_sorted, dim=0, return_inverse=True)

    mid_pos = (v_pos[unique_edges[:, 0]] + v_pos[unique_edges[:, 1]]) / 2.0
    new_v_pos = torch.cat([v_pos, mid_pos], dim=0)

    mid_idx = inverse.reshape(n_faces, 3) + V

    v0 = t_pos_idx[:, 0]
    v1 = t_pos_idx[:, 1]
    v2 = t_pos_idx[:, 2]
    m01 = mid_idx[:, 0]
    m12 = mid_idx[:, 1]
    m20 = mid_idx[:, 2]

    new_faces = torch.stack(
        [
            torch.stack([v0, m01, m20], dim=1),
            torch.stack([m01, v1, m12], dim=1),
            torch.stack([m20, m12, v2], dim=1),
            torch.stack([m01, m12, m20], dim=1),
        ],
        dim=1,
    ).reshape(-1, 3)

    return new_v_pos, new_faces


def subdivide_mesh(
    v_pos: torch.Tensor,
    t_pos_idx: torch.Tensor,
    levels: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loop subdivision (midpoint variant). Returns ``(v_pos, t_pos_idx)``."""
    v = v_pos
    f = t_pos_idx.long()
    for _ in range(levels):
        v, f = _subdivide_once(v, f)
    return v, f


@dataclass
class SurfelTensors:
    """Per-image visible source pixels mapped onto the canonical 3D surface."""

    canonical_pos: torch.Tensor  # [N, 3]
    color_srgb: torch.Tensor  # [N, 3], source RGB in [0, 1]
    weight: torch.Tensor  # [N], view-angle confidence
    num_raw_pixels: int


@torch.no_grad()
def extract_surfels(
    fauna_outputs: dict,
    highres_image: torch.Tensor,
    ctx,
    subdivide_levels: int = 0,
    cos_threshold: float = 0.2,
    bary_threshold: float = 0.01,
) -> SurfelTensors:
    """Map visible source pixels to canonical 3D surface positions.

    This is the 003-gaussian-texture-fusion representation: rasterize the
    deformed mesh in source-image space, then use the same face IDs and
    barycentrics to interpolate positions on the shared canonical mesh. Unlike
    Fauna's DMTet UV atlas, this keeps every valid source pixel as a surfel and
    avoids sparse triangle-atlas PNGs that are mostly black.
    """
    import nvdiffrast.torch as dr

    deformed = fauna_outputs["shape"]
    canonical = fauna_outputs["prior_shape"]
    mvp = fauna_outputs["mvp"]
    campos = fauna_outputs["campos"]
    device = highres_image.device
    _, _, img_h, img_w = highres_image.shape

    v_def, faces = subdivide_mesh(
        deformed.v_pos[0], deformed.t_pos_idx[0], levels=subdivide_levels
    )
    v_canon, faces_canon = subdivide_mesh(
        canonical.v_pos[0], canonical.t_pos_idx[0], levels=subdivide_levels
    )
    if v_def.shape[0] != v_canon.shape[0] or not torch.equal(faces, faces_canon):
        raise RuntimeError(
            "Canonical/deformed topology mismatch; cannot extract surfels. "
            "Rebuild the consensus canonical mesh."
        )

    V = v_def.shape[0]
    faces_int = faces.int().contiguous()

    v_h = torch.cat([v_def, torch.ones(V, 1, device=device)], dim=-1).unsqueeze(0)
    v_clip = torch.bmm(v_h, mvp.transpose(-1, -2)).float()
    rast, _ = dr.rasterize(ctx, v_clip, faces_int, (img_h, img_w))

    face_ids = rast[0, :, :, 3]
    visible = face_ids > 0
    num_raw_pixels = int(visible.sum().item())
    if not visible.any():
        empty = torch.empty((0, 3), device=device)
        return SurfelTensors(
            canonical_pos=empty,
            color_srgb=empty,
            weight=torch.empty((0,), device=device),
            num_raw_pixels=num_raw_pixels,
        )

    bary = rast[0, :, :, :2]
    bary_w = 1.0 - bary[..., 0] - bary[..., 1]
    bary_full = torch.stack([bary_w, bary[..., 0], bary[..., 1]], dim=-1)
    valid = visible & (bary_full.min(dim=-1).values > bary_threshold)

    def_nrm = _compute_vertex_normals(v_def, faces.long())
    def_nrm_interp, _ = dr.interpolate(
        def_nrm.unsqueeze(0).contiguous(), rast, faces_int
    )
    def_nrm_interp = def_nrm_interp[0]
    def_nrm_interp = def_nrm_interp / (def_nrm_interp.norm(dim=-1, keepdim=True) + 1e-8)
    def_pos_interp, _ = dr.interpolate(v_def.unsqueeze(0).contiguous(), rast, faces_int)
    def_pos_interp = def_pos_interp[0]
    view_dir = campos[0].unsqueeze(0).unsqueeze(0) - def_pos_interp
    view_dir = view_dir / (view_dir.norm(dim=-1, keepdim=True) + 1e-8)
    cos_weight = (def_nrm_interp * view_dir).sum(dim=-1).abs()
    valid = valid & (cos_weight > cos_threshold)

    if not valid.any():
        empty = torch.empty((0, 3), device=device)
        return SurfelTensors(
            canonical_pos=empty,
            color_srgb=empty,
            weight=torch.empty((0,), device=device),
            num_raw_pixels=num_raw_pixels,
        )

    canon_pos_interp, _ = dr.interpolate(
        v_canon.unsqueeze(0).contiguous(), rast, faces_int
    )
    canon_pos = canon_pos_interp[0][valid]
    y_coords, x_coords = torch.where(valid)
    color_srgb = highres_image[0, :, y_coords, x_coords].T
    weights = cos_weight[valid]

    return SurfelTensors(
        canonical_pos=canon_pos,
        color_srgb=color_srgb,
        weight=weights,
        num_raw_pixels=num_raw_pixels,
    )


@torch.no_grad()
def extract_vertex_colors(
    fauna_outputs: dict,
    highres_image: torch.Tensor,
    ctx,
    subdivide_levels: int = 0,
    cos_threshold: float = 0.2,
    bary_threshold: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize source image at full resolution and accumulate per-vertex colors.

    .. note::
       ``subdivide_levels`` defaults to ``0`` to match the
       ``apply_canonical_uv`` runtime guard (UV subdivision is not yet
       implemented). Pass a non-zero value only in standalone diagnostic
       use; the Luigi pipeline will refuse it.

    Args:
        fauna_outputs: Dict from :meth:`FaunaInference.infer`.
        highres_image: ``[1, 3, H, W]`` sRGB float in ``[0, 1]``.
        ctx: nvdiffrast CUDA context.
        subdivide_levels: Loop subdivision depth applied to both deformed and
            canonical (prior) mesh in lockstep, so they share topology.
        cos_threshold: Minimum ``|cos(normal, view_dir)|`` to keep a pixel.
        bary_threshold: Minimum barycentric coordinate (silhouette guard).

    Returns:
        Tuple ``(vertex_colors, vertex_weights, canonical_v_pos, canonical_t_pos_idx)``:

        - ``vertex_colors``: ``[V, 3]`` linear-RGB averaged colors. Vertices with
          zero accumulated weight have color 0.
        - ``vertex_weights``: ``[V]`` cumulative confidence per vertex.
        - ``canonical_v_pos``: ``[V, 3]`` subdivided canonical mesh vertices.
        - ``canonical_t_pos_idx``: ``[F, 3]`` subdivided face indices, shared with
          the deformed mesh.
    """
    import nvdiffrast.torch as dr

    deformed = fauna_outputs["shape"]
    canonical = fauna_outputs["prior_shape"]
    mvp = fauna_outputs["mvp"]
    campos = fauna_outputs["campos"]
    device = highres_image.device
    _, _, img_h, img_w = highres_image.shape

    # Subdivide both meshes consistently. Same edge structure → identical
    # vertex count and topology.
    v_def, faces = subdivide_mesh(
        deformed.v_pos[0], deformed.t_pos_idx[0], levels=subdivide_levels
    )
    v_canon, faces_canon = subdivide_mesh(
        canonical.v_pos[0], canonical.t_pos_idx[0], levels=subdivide_levels
    )
    if v_def.shape[0] != v_canon.shape[0]:
        raise RuntimeError(
            f"Topology mismatch after subdivision: deformed has {v_def.shape[0]} "
            f"verts, canonical has {v_canon.shape[0]}"
        )
    # Same shape AND same indices: dual-mesh interpolation requires that the
    # i-th face of the deformed mesh corresponds to the i-th face of the
    # canonical. A subdivision divergence (different vertex orderings,
    # different DMTet outputs) would scramble vertex colors when rendered
    # against ``prior_shape.t_pos_idx``.
    if not torch.equal(faces, faces_canon):
        raise RuntimeError(
            "Subdivided face arrays diverged between deformed and canonical "
            "meshes; dual-mesh interpolation would scramble vertex colors. "
            "This typically means the deformed and canonical meshes have "
            "different topology — rebuild the consensus canonical mesh."
        )

    V = v_def.shape[0]
    faces_int = faces.int()

    # Project deformed vertices to clip space.
    v_h = torch.cat([v_def, torch.ones(V, 1, device=device)], dim=-1).unsqueeze(0)
    v_clip = torch.bmm(v_h, mvp.transpose(-1, -2)).float()

    rast, _ = dr.rasterize(ctx, v_clip, faces_int, (img_h, img_w))
    face_ids = rast[0, :, :, 3]
    visible = face_ids > 0
    if not visible.any():
        return (
            torch.zeros(V, 3, device=device),
            torch.zeros(V, device=device),
            v_canon,
            faces,
        )

    # Barycentrics (rast stores u, v; w = 1 - u - v).
    bary = rast[0, :, :, :2]
    bary_w = 1.0 - bary[..., 0] - bary[..., 1]
    bary_full = torch.stack([bary_w, bary[..., 0], bary[..., 1]], dim=-1)  # [H, W, 3]
    bary_min = bary_full.min(dim=-1).values
    valid = visible & (bary_min > bary_threshold)

    # View-angle weighting using deformed normals.
    def_nrm = _compute_vertex_normals(v_def, faces.long())
    def_nrm_interp, _ = dr.interpolate(
        def_nrm.unsqueeze(0).contiguous(), rast, faces_int
    )
    def_nrm_interp = def_nrm_interp[0]
    def_nrm_interp = def_nrm_interp / (def_nrm_interp.norm(dim=-1, keepdim=True) + 1e-8)
    def_pos_interp, _ = dr.interpolate(v_def.unsqueeze(0).contiguous(), rast, faces_int)
    def_pos_interp = def_pos_interp[0]
    view_dir = campos[0].unsqueeze(0).unsqueeze(0) - def_pos_interp
    view_dir = view_dir / (view_dir.norm(dim=-1, keepdim=True) + 1e-8)
    cos_weight = (def_nrm_interp * view_dir).sum(dim=-1).abs()
    valid = valid & (cos_weight > cos_threshold)

    if not valid.any():
        return (
            torch.zeros(V, 3, device=device),
            torch.zeros(V, device=device),
            v_canon,
            faces,
        )

    # Gather per-pixel colors (sRGB → linear).
    y_coords, x_coords = torch.where(valid)
    pixel_colors_srgb = highres_image[0, :, y_coords, x_coords].T  # [N, 3]
    pixel_colors_linear = srgb_to_linear(pixel_colors_srgb)

    # Per-pixel barycentric weights and target vertex indices.
    bary_pix = bary_full[valid]  # [N, 3]
    cos_pix = cos_weight[valid]  # [N]
    face_ids_pix = (face_ids[valid].long() - 1).clamp(min=0)  # [N], 1-indexed → 0
    tri_verts = faces.long()[face_ids_pix]  # [N, 3]

    # Accumulate weighted color at each of the triangle's 3 vertices.
    vertex_colors = torch.zeros(V, 3, device=device)
    vertex_weights = torch.zeros(V, device=device)

    for corner in range(3):
        idx = tri_verts[:, corner]  # [N]
        w = bary_pix[:, corner] * cos_pix  # [N]
        vertex_weights.scatter_add_(0, idx, w)
        vertex_colors.scatter_add_(
            0, idx.unsqueeze(-1).expand(-1, 3), pixel_colors_linear * w.unsqueeze(-1)
        )

    nz = vertex_weights > 1e-8
    vertex_colors[nz] = vertex_colors[nz] / vertex_weights[nz].unsqueeze(-1)

    return vertex_colors, vertex_weights, v_canon, faces
