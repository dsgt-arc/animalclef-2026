"""Phase 1: Extract per-vertex colors from high-res images via nvdiffrast rasterization.

Pipeline:
1. Subdivide Fauna mesh (Loop subdivision) for higher vertex density
2. Rasterize at original image resolution
3. Scatter image pixel colors to vertices weighted by viewing angle
4. Save per-image vertex color arrays for later merging
"""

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
# Core extraction
# ---------------------------------------------------------------------------


@dataclass
class VertexColorResult:
    """Per-image vertex color extraction result."""

    colors: np.ndarray  # [V, 3] weighted color sum (linear RGB)
    weights: np.ndarray  # [V,] accumulated weight
    positions: np.ndarray  # [V, 3] vertex positions


def _nearest_vertex_map(
    src_pos: torch.Tensor, dst_pos: torch.Tensor, chunk_size: int = 4096
) -> torch.Tensor:
    """For each vertex in dst, find the nearest vertex in src.

    Args:
        src_pos: [V_src, 3] source vertex positions.
        dst_pos: [V_dst, 3] destination vertex positions.
        chunk_size: Process dst in chunks to limit memory.

    Returns:
        [V_dst] index into src for each dst vertex.
    """
    indices = []
    for i in range(0, dst_pos.shape[0], chunk_size):
        chunk = dst_pos[i : i + chunk_size]  # [C, 3]
        dists = torch.cdist(chunk.unsqueeze(0), src_pos.unsqueeze(0))[0]  # [C, V_src]
        indices.append(dists.argmin(dim=1))
    return torch.cat(indices)


def extract_vertex_colors(
    fauna_outputs: dict,
    highres_image: torch.Tensor,
    ctx,
    ref_mesh: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    subdivide_levels: int = 2,
) -> VertexColorResult:
    """Extract per-vertex colors from a high-res image via nvdiffrast rasterization.

    Strategy: rasterize using the per-image deformed mesh (good camera alignment),
    then transfer vertex colors to a fixed reference mesh via nearest-neighbor mapping.
    This ensures consistent vertex count across all images for merging.

    Args:
        fauna_outputs: Dict from FaunaInference.infer().
        highres_image: Original image [1, 3, H, W] in sRGB [0,1].
        ctx: nvdiffrast CUDA context.
        ref_mesh: Pre-subdivided reference mesh (v_pos, t_pos_idx, v_nrm) with
            fixed topology for output. Colors are extracted on the per-image mesh
            then transferred to ref_mesh vertices via nearest-neighbor.
            If None, uses per-image mesh directly (output vertex count may vary).
        subdivide_levels: Loop subdivision depth (default 2).

    Returns:
        VertexColorResult with weighted colors in linear RGB.
        If ref_mesh is provided, output vertex count matches ref_mesh.
    """
    import nvdiffrast.torch as dr

    # Use per-image deformed shape for rasterization (matches mvp camera)
    mesh = fauna_outputs["shape"]
    mvp = fauna_outputs["mvp"]
    device = highres_image.device

    _, _, img_h, img_w = highres_image.shape

    # Subdivide the per-image mesh for rasterization
    v_pos_img, t_pos_idx_img, v_nrm_img = subdivide_mesh(
        mesh.v_pos[0], mesh.t_pos_idx[0], levels=subdivide_levels
    )

    V_img = v_pos_img.shape[0]

    # Output vertex count: ref_mesh if provided, else per-image
    if ref_mesh is not None:
        V_out = ref_mesh[0].shape[0]
        ref_v_pos = ref_mesh[0]
    else:
        V_out = V_img
        ref_v_pos = v_pos_img

    # 2. Rasterize at original image resolution
    v_pos_h = torch.cat(
        [v_pos_img, torch.ones(V_img, 1, device=device)], dim=-1
    ).unsqueeze(0)  # [1, V, 4]
    v_clip = torch.bmm(v_pos_h, mvp.transpose(-1, -2)).float()  # [1, V, 4]

    rast, _ = dr.rasterize(ctx, v_clip, t_pos_idx_img.int(), (img_h, img_w))

    face_ids = rast[0, :, :, 3]  # [H, W]
    visible = face_ids > 0  # [H, W]

    if not visible.any():
        return VertexColorResult(
            colors=np.zeros((V_out, 3), dtype=np.float32),
            weights=np.zeros(V_out, dtype=np.float32),
            positions=ref_v_pos.detach().cpu().numpy(),
        )

    # 3. Get barycentric coords from rasterization
    bary = rast[0, :, :, :2]  # [H, W, 2]
    bary_w = 1.0 - bary[..., 0] - bary[..., 1]
    bary_full = torch.stack([bary_w, bary[..., 0], bary[..., 1]], dim=-1)  # [H, W, 3]

    tri_ids = face_ids.long() - 1  # [H, W], 0-indexed

    # 4. Interpolate surface normals at visible pixels
    v_nrm_batch = v_nrm_img.unsqueeze(0).contiguous()
    nrm_interp, _ = dr.interpolate(v_nrm_batch, rast, t_pos_idx_img.int())
    nrm_interp = nrm_interp[0]  # [H, W, 3]

    # View direction
    campos = fauna_outputs["campos"]  # [1, 3]
    pos_interp, _ = dr.interpolate(
        v_pos_img.unsqueeze(0).contiguous(), rast, t_pos_idx_img.int()
    )
    pos_interp = pos_interp[0]  # [H, W, 3]

    view_dir = campos[0].unsqueeze(0).unsqueeze(0) - pos_interp
    view_dir = view_dir / (view_dir.norm(dim=-1, keepdim=True) + 1e-8)
    nrm_interp = nrm_interp / (nrm_interp.norm(dim=-1, keepdim=True) + 1e-8)

    cos_weight = (nrm_interp * view_dir).sum(dim=-1)  # [H, W]

    # 5. Edge guarding
    valid = visible & (cos_weight > 0.1)
    bary_min = bary_full.min(dim=-1).values
    valid = valid & (bary_min > 0.01)

    if not valid.any():
        return VertexColorResult(
            colors=np.zeros((V_out, 3), dtype=np.float32),
            weights=np.zeros(V_out, dtype=np.float32),
            positions=ref_v_pos.detach().cpu().numpy(),
        )

    # 6. Get pixel colors in linear RGB
    y_coords, x_coords = torch.where(valid)
    pixel_colors_srgb = highres_image[0, :, y_coords, x_coords].T  # [N, 3]
    pixel_colors = srgb_to_linear(pixel_colors_srgb)

    pixel_weight = cos_weight[valid].clamp(min=0)

    # 7. Scatter weighted colors to per-image mesh vertices
    valid_tri_ids = tri_ids[valid]
    valid_bary = bary_full[valid]
    v_idx = t_pos_idx_img[valid_tri_ids]  # [N, 3]

    img_colors = torch.zeros(V_img, 3, device=device, dtype=torch.float32)
    img_weights = torch.zeros(V_img, device=device, dtype=torch.float32)

    for k in range(3):
        w = pixel_weight * valid_bary[:, k]
        idx = v_idx[:, k]
        img_colors.scatter_add_(
            0, idx.unsqueeze(1).expand(-1, 3), pixel_colors * w.unsqueeze(1)
        )
        img_weights.scatter_add_(0, idx, w)

    # 8. Transfer to reference mesh via nearest-neighbor mapping
    if ref_mesh is not None:
        nn_map = _nearest_vertex_map(v_pos_img, ref_v_pos)  # [V_out] -> V_img
        out_colors = img_colors[nn_map]  # [V_out, 3]
        out_weights = img_weights[nn_map]  # [V_out]
    else:
        out_colors = img_colors
        out_weights = img_weights

    return VertexColorResult(
        colors=out_colors.detach().cpu().numpy(),
        weights=out_weights.detach().cpu().numpy(),
        positions=ref_v_pos.detach().cpu().numpy(),
    )


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def save_vertex_colors(result: VertexColorResult, path: str | Path):
    """Save vertex color result to .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        colors=result.colors,
        weights=result.weights,
        positions=result.positions,
    )


def load_vertex_colors(path: str | Path) -> VertexColorResult:
    """Load vertex color result from .npz file."""
    data = np.load(path)
    return VertexColorResult(
        colors=data["colors"],
        weights=data["weights"],
        positions=data["positions"],
    )
