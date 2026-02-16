"""Phase 1: Extract surfels from high-res images via nvdiffrast rasterization.

Pipeline:
1. Subdivide Fauna mesh (Loop subdivision) for higher vertex density
2. Rasterize deformed mesh at original image resolution
3. Dual-mesh interpolation: map each visible pixel to canonical surface position
4. Apply foreground mask + color normalization
5. Pack valid pixels into a SurfelCloud for later Gaussian fusion
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Color space
# ---------------------------------------------------------------------------


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    """Convert sRGB [0,1] to linear RGB (piecewise)."""
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB to sRGB [0,1] (piecewise)."""
    return torch.where(
        x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=1e-8) ** (1.0 / 2.4) - 0.055
    )


# ---------------------------------------------------------------------------
# Loop subdivision
# ---------------------------------------------------------------------------


def subdivide_mesh(
    v_pos: torch.Tensor,
    t_pos_idx: torch.Tensor,
    v_nrm: torch.Tensor | None = None,
    levels: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Loop subdivision: split each triangle into 4 per level.

    Args:
        v_pos: Vertex positions [V, 3].
        t_pos_idx: Triangle indices [F, 3] (int/long).
        v_nrm: Optional vertex normals [V, 3].
        levels: Number of subdivision levels.

    Returns:
        (new_v_pos, new_t_pos_idx, new_v_nrm) — normals are re-computed
        from geometry if v_nrm is None or after subdivision.
    """
    v = v_pos
    f = t_pos_idx.long()

    for _ in range(levels):
        v, f = _subdivide_once(v, f)

    # Re-compute normals from geometry
    nrm = _compute_vertex_normals(v, f)

    return v, f, nrm


def _subdivide_once(
    v_pos: torch.Tensor, t_pos_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One level of Loop subdivision (midpoint variant).

    Inserts a new vertex at each edge midpoint, creating 4 triangles per original.
    """
    V = v_pos.shape[0]
    n_faces = t_pos_idx.shape[0]

    # Build edge list (sorted pairs to deduplicate)
    edges_per_face = torch.stack(
        [
            t_pos_idx[:, [0, 1]],
            t_pos_idx[:, [1, 2]],
            t_pos_idx[:, [2, 0]],
        ],
        dim=1,
    )  # [F, 3, 2]
    edges_flat = edges_per_face.reshape(-1, 2)  # [3F, 2]

    # Sort each edge so (min, max) for deduplication
    edges_sorted, _ = edges_flat.sort(dim=1)

    # Unique edges
    unique_edges, inverse = torch.unique(edges_sorted, dim=0, return_inverse=True)

    # New vertex at each edge midpoint
    mid_pos = (v_pos[unique_edges[:, 0]] + v_pos[unique_edges[:, 1]]) / 2.0  # [E, 3]
    new_v_pos = torch.cat([v_pos, mid_pos], dim=0)  # [V+E, 3]

    # Map each half-edge to its midpoint vertex index
    mid_idx = inverse.reshape(n_faces, 3) + V  # [F, 3] — midpoint of edges 01, 12, 20

    # Original vertex indices per face
    v0 = t_pos_idx[:, 0]
    v1 = t_pos_idx[:, 1]
    v2 = t_pos_idx[:, 2]
    m01 = mid_idx[:, 0]
    m12 = mid_idx[:, 1]
    m20 = mid_idx[:, 2]

    # 4 sub-triangles per face
    new_faces = torch.stack(
        [
            torch.stack([v0, m01, m20], dim=1),
            torch.stack([m01, v1, m12], dim=1),
            torch.stack([m20, m12, v2], dim=1),
            torch.stack([m01, m12, m20], dim=1),
        ],
        dim=1,
    ).reshape(-1, 3)  # [4F, 3]

    return new_v_pos, new_faces


def _compute_vertex_normals(
    v_pos: torch.Tensor, t_pos_idx: torch.Tensor
) -> torch.Tensor:
    """Compute area-weighted vertex normals."""
    v0 = v_pos[t_pos_idx[:, 0]]
    v1 = v_pos[t_pos_idx[:, 1]]
    v2 = v_pos[t_pos_idx[:, 2]]

    face_normals = torch.cross(v1 - v0, v2 - v0, dim=1)  # [F, 3], not normalized

    vertex_normals = torch.zeros_like(v_pos)
    vertex_normals.scatter_add_(0, t_pos_idx[:, 0:1].expand(-1, 3), face_normals)
    vertex_normals.scatter_add_(0, t_pos_idx[:, 1:2].expand(-1, 3), face_normals)
    vertex_normals.scatter_add_(0, t_pos_idx[:, 2:3].expand(-1, 3), face_normals)

    norms = vertex_normals.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return vertex_normals / norms


# ---------------------------------------------------------------------------
# High-res image loading
# ---------------------------------------------------------------------------


def load_highres_image(path: str | Path, device: torch.device) -> torch.Tensor:
    """Load image as [1, 3, H, W] float32 tensor in [0,1]."""
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    img = Image.open(path).convert("RGB")
    return to_tensor(img).unsqueeze(0).to(device)  # [1, 3, H, W]


def find_highres_image(image_id: str, identity: str, highres_root: Path) -> Path | None:
    """Find original high-res image in CzechLynx directory structure.

    Prepared images use 'img_NNNNN_rgb.png', originals use 'NNNNN_identity.jpg'.
    Strips the 'img_' prefix to recover the numeric ID.

    Searches: {highres_root}/CzechLynx/*/{identity}/{numeric_id}_{identity}.*
    """
    search_dir = highres_root / "CzechLynx"
    if not search_dir.exists():
        return None

    # Strip 'img_' prefix from prepared image naming convention
    numeric_id = image_id.removeprefix("img_")

    # Try globbing: CzechLynx/{region}/{identity}/{numeric_id}_{identity}.*
    pattern = f"*/{identity}/{numeric_id}_{identity}.*"
    matches = list(search_dir.glob(pattern))
    if matches:
        return matches[0]

    # Fallback: try with original image_id (no prefix stripping)
    pattern2 = f"*/{identity}/{image_id}_{identity}.*"
    matches2 = list(search_dir.glob(pattern2))
    if matches2:
        return matches2[0]

    return None


# ---------------------------------------------------------------------------
# Surfel extraction (dual-mesh interpolation)
# ---------------------------------------------------------------------------


@dataclass
class SurfelCloud:
    """Per-image surfel (surface element) extraction result.

    Each surfel is a foreground pixel mapped to the canonical mesh surface
    via dual-mesh interpolation.  Decouples texture resolution from mesh
    vertex density.
    """

    canonical_pos: np.ndarray  # [N, 3] position on canonical surface
    canonical_normal: np.ndarray  # [N, 3] normal from canonical mesh
    color: np.ndarray  # [N, 3] linear RGB
    weight: np.ndarray  # [N,] viewing angle confidence
    image_id: str
    num_raw_pixels: int  # foreground pixels before filtering


def extract_surfels(
    fauna_outputs: dict,
    highres_image: torch.Tensor,
    ctx,
    canonical_v_pos: torch.Tensor,
    canonical_t_pos_idx: torch.Tensor,
    foreground_mask: np.ndarray | None = None,
    color_norm_fn: Callable | None = None,
    subdivide_levels: int = 2,
    cos_threshold: float = 0.2,
    bary_threshold: float = 0.01,
) -> SurfelCloud | None:
    """Extract surfels from a high-res image via dual-mesh interpolation.

    Core idea: rasterize the **deformed** mesh at image resolution to get
    per-pixel (triangle_id, barycentrics). Then use those same indices to
    interpolate positions and normals from the **canonical** mesh.  Since
    ``infer_with_canonical()`` guarantees identical ``t_pos_idx``, the
    canonical and deformed meshes share face topology after subdivision.

    Args:
        fauna_outputs: Dict from FaunaInference.infer_with_canonical().
        highres_image: Original image [1, 3, H, W] in sRGB [0,1].
        ctx: nvdiffrast CUDA context.
        canonical_v_pos: Subdivided canonical vertex positions [V, 3].
        canonical_t_pos_idx: Subdivided canonical face indices [F, 3].
        foreground_mask: Optional [H, W] binary mask (1 = foreground).
        color_norm_fn: Optional callable(pixels_srgb [N,3]) -> [N,3] for
            affine color normalization (operates on sRGB [0,1]).
        subdivide_levels: Loop subdivision depth.
        cos_threshold: Minimum |cos(normal, view_dir)| to keep a surfel.
        bary_threshold: Minimum barycentric coordinate (edge guard).

    Returns:
        SurfelCloud with valid surfels, or None if no valid pixels.
    """
    import nvdiffrast.torch as dr

    mesh = fauna_outputs["shape"]
    mvp = fauna_outputs["mvp"]
    device = highres_image.device

    _, _, img_h, img_w = highres_image.shape

    # 1. Subdivide deformed mesh for rasterization
    v_pos_def, t_pos_idx_sub, _ = subdivide_mesh(
        mesh.v_pos[0], mesh.t_pos_idx[0], levels=subdivide_levels
    )

    V_sub = v_pos_def.shape[0]

    # Topology check
    assert V_sub == canonical_v_pos.shape[0], (
        f"Topology mismatch: deformed has {V_sub} verts, "
        f"canonical has {canonical_v_pos.shape[0]}"
    )

    # 2. Rasterize deformed mesh at image resolution
    v_pos_h = torch.cat(
        [v_pos_def, torch.ones(V_sub, 1, device=device)], dim=-1
    ).unsqueeze(0)
    v_clip = torch.bmm(v_pos_h, mvp.transpose(-1, -2)).float()

    faces_int = t_pos_idx_sub.int()
    rast, _ = dr.rasterize(ctx, v_clip, faces_int, (img_h, img_w))

    face_ids = rast[0, :, :, 3]  # [H, W]
    visible = face_ids > 0

    # 3. Apply foreground mask
    if foreground_mask is not None:
        fg_mask_t = torch.from_numpy(foreground_mask).to(
            device=device, dtype=torch.bool
        )
        assert fg_mask_t.shape == (img_h, img_w), (
            f"Mask shape {fg_mask_t.shape} != image shape ({img_h}, {img_w})"
        )
        visible = visible & fg_mask_t

    num_raw_pixels = int(visible.sum().item())

    if not visible.any():
        return None

    # 4. Barycentrics and edge guard
    bary = rast[0, :, :, :2]
    bary_w = 1.0 - bary[..., 0] - bary[..., 1]
    bary_full = torch.stack([bary_w, bary[..., 0], bary[..., 1]], dim=-1)

    bary_min = bary_full.min(dim=-1).values
    valid = visible & (bary_min > bary_threshold)

    # 5. Dual-mesh interpolation: canonical positions + normals
    canon_v_batch = canonical_v_pos.unsqueeze(0).contiguous()
    canon_pos_interp, _ = dr.interpolate(canon_v_batch, rast, faces_int)
    canon_pos_interp = canon_pos_interp[0]  # [H, W, 3]

    canon_nrm = _compute_vertex_normals(canonical_v_pos, canonical_t_pos_idx)
    canon_nrm_batch = canon_nrm.unsqueeze(0).contiguous()
    canon_nrm_interp, _ = dr.interpolate(canon_nrm_batch, rast, faces_int)
    canon_nrm_interp = canon_nrm_interp[0]  # [H, W, 3]
    canon_nrm_interp = canon_nrm_interp / (
        canon_nrm_interp.norm(dim=-1, keepdim=True) + 1e-8
    )

    # 6. Viewing angle weight (using deformed normals + camera position)
    def_nrm = _compute_vertex_normals(v_pos_def, t_pos_idx_sub)
    def_nrm_batch = def_nrm.unsqueeze(0).contiguous()
    def_nrm_interp, _ = dr.interpolate(def_nrm_batch, rast, faces_int)
    def_nrm_interp = def_nrm_interp[0]
    def_nrm_interp = def_nrm_interp / (def_nrm_interp.norm(dim=-1, keepdim=True) + 1e-8)

    campos = fauna_outputs["campos"]  # [1, 3]
    def_pos_batch = v_pos_def.unsqueeze(0).contiguous()
    def_pos_interp, _ = dr.interpolate(def_pos_batch, rast, faces_int)
    def_pos_interp = def_pos_interp[0]

    view_dir = campos[0].unsqueeze(0).unsqueeze(0) - def_pos_interp
    view_dir = view_dir / (view_dir.norm(dim=-1, keepdim=True) + 1e-8)

    cos_weight = (def_nrm_interp * view_dir).sum(dim=-1).abs()
    valid = valid & (cos_weight > cos_threshold)

    if not valid.any():
        return None

    # 7. Gather valid pixel colors
    y_coords, x_coords = torch.where(valid)
    pixel_colors_srgb = highres_image[0, :, y_coords, x_coords].T  # [N, 3]

    # Apply color normalization in sRGB space (if provided)
    if color_norm_fn is not None:
        pixel_colors_srgb_np = pixel_colors_srgb.cpu().numpy()
        pixel_colors_srgb_np = color_norm_fn(pixel_colors_srgb_np)
        pixel_colors_srgb = torch.from_numpy(pixel_colors_srgb_np).to(device)

    pixel_colors_linear = srgb_to_linear(pixel_colors_srgb)

    # 8. Gather canonical positions, normals, weights
    canon_pos_valid = canon_pos_interp[valid]  # [N, 3]
    canon_nrm_valid = canon_nrm_interp[valid]  # [N, 3]
    weights_valid = cos_weight[valid]  # [N]

    return SurfelCloud(
        canonical_pos=canon_pos_valid.detach().cpu().numpy().astype(np.float32),
        canonical_normal=canon_nrm_valid.detach().cpu().numpy().astype(np.float32),
        color=pixel_colors_linear.detach().cpu().numpy().astype(np.float32),
        weight=weights_valid.detach().cpu().numpy().astype(np.float32),
        image_id="",
        num_raw_pixels=num_raw_pixels,
    )


# ---------------------------------------------------------------------------
# Surfel I/O
# ---------------------------------------------------------------------------


def save_surfels(cloud: SurfelCloud, path: str | Path):
    """Save surfel cloud to .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        canonical_pos=cloud.canonical_pos,
        canonical_normal=cloud.canonical_normal,
        color=cloud.color,
        weight=cloud.weight,
        image_id=np.array(cloud.image_id),
        num_raw_pixels=np.array(cloud.num_raw_pixels),
    )


def load_surfels(path: str | Path) -> SurfelCloud:
    """Load surfel cloud from .npz file."""
    data = np.load(path, allow_pickle=False)
    return SurfelCloud(
        canonical_pos=data["canonical_pos"],
        canonical_normal=data["canonical_normal"],
        color=data["color"],
        weight=data["weight"],
        image_id=str(data["image_id"]),
        num_raw_pixels=int(data["num_raw_pixels"]),
    )
