"""Phase 3: Render vertex-colored mesh or surfel point clouds from multiple viewpoints."""

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def make_orbit_mvp(
    center: list[float],
    distance: float,
    azimuth_deg: float,
    elevation_deg: float = 15.0,
    fov_deg: float = 25.0,
) -> torch.Tensor:
    """Create MVP matrix for an orbit camera (Y-up)."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)

    eye = torch.tensor(
        [
            center[0] + distance * math.cos(el) * math.sin(az),
            center[1] + distance * math.sin(el),
            center[2] + distance * math.cos(el) * math.cos(az),
        ],
        dtype=torch.float32,
    )
    center_t = torch.tensor(center, dtype=torch.float32)

    # lookAt
    f = center_t - eye
    f = f / f.norm()
    up = torch.tensor([0.0, 1.0, 0.0])
    s = torch.linalg.cross(f, up)
    if s.norm() < 1e-6:
        up = torch.tensor([0.0, 0.0, 1.0])
        s = torch.linalg.cross(f, up)
    s = s / s.norm()
    u = torch.linalg.cross(s, f)

    view = torch.eye(4)
    view[0, :3] = s
    view[1, :3] = u
    view[2, :3] = -f
    view[0, 3] = -torch.dot(s, eye)
    view[1, 3] = -torch.dot(u, eye)
    view[2, 3] = torch.dot(f, eye)

    # Perspective projection (flip Y to match image convention: row 0 = top)
    fov = math.radians(fov_deg)
    f_val = 1.0 / math.tan(fov / 2.0)
    near, far = 0.01, 100.0
    proj = torch.zeros(4, 4)
    proj[0, 0] = f_val
    proj[1, 1] = -f_val  # Negate Y
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = 2 * far * near / (near - far)
    proj[3, 2] = -1.0

    return proj @ view


def render_vertex_colored_mesh(
    v_pos: torch.Tensor,
    t_pos_idx: torch.Tensor,
    vertex_colors: torch.Tensor,
    mvp: torch.Tensor,
    ctx,
    resolution: tuple[int, int],
    bg_color: tuple[float, float, float] = (0.15, 0.15, 0.15),
) -> torch.Tensor:
    """Render mesh with per-vertex colors using nvdiffrast.

    Args:
        v_pos: Vertex positions [V, 3].
        t_pos_idx: Triangle indices [F, 3].
        vertex_colors: Per-vertex RGB [V, 3] in [0,1].
        mvp: Model-view-projection matrix [4, 4].
        ctx: nvdiffrast CUDA context.
        resolution: (H, W) render resolution.
        bg_color: Background color RGB.

    Returns:
        Rendered image [H, W, 3] in [0,1].
    """
    import nvdiffrast.torch as dr

    device = v_pos.device

    # Project vertices to clip space
    v_h = torch.cat([v_pos, torch.ones(v_pos.shape[0], 1, device=device)], dim=-1)
    v_clip = (mvp.to(device) @ v_h.T).T.unsqueeze(0).float().contiguous()  # [1, V, 4]

    # Rasterize
    tri = t_pos_idx.int().contiguous()
    rast, _ = dr.rasterize(ctx, v_clip, tri, resolution)

    # Interpolate vertex colors
    vc_batch = vertex_colors.unsqueeze(0).contiguous()  # [1, V, 3]
    color_interp, _ = dr.interpolate(vc_batch, rast, tri)  # [1, H, W, 3]

    # Compose with background
    visible = (rast[..., 3:] > 0).float()  # [1, H, W, 1]
    bg = torch.tensor(bg_color, device=device).view(1, 1, 1, 3)
    result = color_interp * visible + bg * (1.0 - visible)

    return result[0]  # [H, W, 3]


def render_multiview_grid(
    v_pos: torch.Tensor,
    t_pos_idx: torch.Tensor,
    vertex_colors: torch.Tensor,
    ctx,
    resolution: int = 512,
    azimuths: list[float] | None = None,
) -> np.ndarray:
    """Render 8 orbit views in a 2x4 grid.

    Returns:
        np.ndarray [2*res, 4*res, 3] uint8.
    """
    if azimuths is None:
        azimuths = [0, 45, 90, 135, 180, 225, 270, 315]

    labels = [
        "Front",
        "Front-R",
        "Right",
        "Back-R",
        "Back",
        "Back-L",
        "Left",
        "Front-L",
    ]

    # Compute mesh center and viewing distance
    v_min = v_pos.min(dim=0).values
    v_max = v_pos.max(dim=0).values
    center = ((v_min + v_max) / 2).cpu().tolist()
    extent = (v_max - v_min).cpu()
    distance = max(extent[0], extent[1], extent[2]).item() * 2.5

    res = (resolution, resolution)
    renders = []

    for az, label in zip(azimuths, labels):
        mvp = make_orbit_mvp(center, distance, az, elevation_deg=15, fov_deg=25)
        rendered = render_vertex_colored_mesh(
            v_pos, t_pos_idx, vertex_colors, mvp, ctx, res
        )
        rendered_np = (rendered.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
        rendered_np = _add_label(rendered_np, label)
        renders.append(rendered_np)

    # 2x4 grid
    rows, cols = 2, 4
    grid = np.zeros((rows * resolution, cols * resolution, 3), dtype=np.uint8)
    for i, r in enumerate(renders):
        row, col = divmod(i, cols)
        y, x = row * resolution, col * resolution
        grid[y : y + resolution, x : x + resolution] = r

    return grid


def _add_label(img_np: np.ndarray, label: str) -> np.ndarray:
    """Add text label to top-left of image."""
    from PIL import ImageDraw

    img = Image.fromarray(img_np)
    draw = ImageDraw.Draw(img)
    draw.text((6, 6), label, fill=(0, 0, 0))
    draw.text((5, 5), label, fill=(255, 255, 255))
    return np.array(img)


def render_surfel_cloud(
    positions: torch.Tensor,
    colors: torch.Tensor,
    mvp: torch.Tensor,
    resolution: tuple[int, int],
    bg_color: tuple[float, float, float] = (0.15, 0.15, 0.15),
    point_size: int = 3,
) -> torch.Tensor:
    """Render a surfel point cloud via projection + z-buffered scatter.

    Args:
        positions: Surfel 3D positions [N, 3].
        colors: Surfel RGB colors [N, 3] in [0,1] (sRGB).
        mvp: Model-view-projection matrix [4, 4].
        resolution: (H, W) render resolution.
        bg_color: Background color RGB.
        point_size: Splat radius in pixels (1 = single pixel).

    Returns:
        Rendered image [H, W, 3] in [0,1].
    """
    device = positions.device
    H, W = resolution
    N = positions.shape[0]

    # Project to clip space
    v_h = torch.cat([positions, torch.ones(N, 1, device=device)], dim=-1)
    clip = (mvp.to(device) @ v_h.T).T  # [N, 4]

    # Cull behind camera
    valid = clip[:, 3] > 0.001

    # Perspective divide
    ndc = clip[:, :3] / clip[:, 3:4].clamp(min=1e-8)

    # NDC to screen coords
    # Note: MVP already negates Y (proj[1,1] = -f_val) for nvdiffrast compat,
    # so we use ndc_y directly (no extra flip).
    sx = (ndc[:, 0] + 1) * 0.5 * W
    sy = (ndc[:, 1] + 1) * 0.5 * H
    sz = ndc[:, 2]  # depth

    # Filter to in-bounds
    half = point_size // 2
    valid = valid & (sx >= half) & (sx < W - half) & (sy >= half) & (sy < H - half)

    sx = sx[valid].long()
    sy = sy[valid].long()
    sz = sz[valid]
    colors_valid = colors[valid]

    # Sort back-to-front (painter's algorithm — front overwrites back)
    order = sz.argsort(descending=True)
    sx = sx[order]
    sy = sy[order]
    colors_valid = colors_valid[order]

    # Initialize framebuffer with background
    fb = torch.zeros(H, W, 3, device=device)
    fb[..., 0] = bg_color[0]
    fb[..., 1] = bg_color[1]
    fb[..., 2] = bg_color[2]

    # Scatter with point_size splatting
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            fb[sy + dy, sx + dx] = colors_valid

    return fb


def render_surfel_multiview_grid(
    positions: torch.Tensor,
    colors: torch.Tensor,
    resolution: int = 512,
    azimuths: list[float] | None = None,
    point_size: int = 3,
) -> np.ndarray:
    """Render surfel point cloud from 8 orbit views in a 2x4 grid.

    Returns:
        np.ndarray [2*res, 4*res, 3] uint8.
    """
    if azimuths is None:
        azimuths = [0, 45, 90, 135, 180, 225, 270, 315]

    labels = [
        "Front",
        "Front-R",
        "Right",
        "Back-R",
        "Back",
        "Back-L",
        "Left",
        "Front-L",
    ]

    # Compute center and distance from point cloud bounds
    v_min = positions.min(dim=0).values
    v_max = positions.max(dim=0).values
    center = ((v_min + v_max) / 2).cpu().tolist()
    extent = (v_max - v_min).cpu()
    distance = max(extent[0], extent[1], extent[2]).item() * 2.5

    res = (resolution, resolution)
    renders = []

    for az, label in zip(azimuths, labels):
        mvp = make_orbit_mvp(center, distance, az, elevation_deg=15, fov_deg=25)
        rendered = render_surfel_cloud(
            positions, colors, mvp, res, point_size=point_size
        )
        rendered_np = (rendered.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
        rendered_np = _add_label(rendered_np, label)
        renders.append(rendered_np)

    rows, cols = 2, 4
    grid = np.zeros((rows * resolution, cols * resolution, 3), dtype=np.uint8)
    for i, r in enumerate(renders):
        row, col = divmod(i, cols)
        y, x = row * resolution, col * resolution
        grid[y : y + resolution, x : x + resolution] = r

    return grid


def make_orbit_camera_pytorch3d(
    center: list[float],
    distance: float,
    azimuth_deg: float,
    elevation_deg: float = 15.0,
    fov_deg: float = 25.0,
    resolution: int = 512,
    device: torch.device | None = None,
):
    """Create a PyTorch3D PerspectiveCameras for an orbit view.

    Returns a cameras object compatible with PointsRenderer.
    """
    from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform

    R, T = look_at_view_transform(
        dist=distance,
        elev=elevation_deg,
        azim=azimuth_deg,
        at=(center,),
    )

    cameras = FoVPerspectiveCameras(
        R=R,
        T=T,
        fov=fov_deg,
        device=device or torch.device("cuda"),
    )
    return cameras


def render_surfels_pytorch3d(
    positions: torch.Tensor,
    colors: torch.Tensor,
    cameras,
    resolution: int = 512,
    radius: float | None = None,
    points_per_pixel: int = 8,
    bg_color: tuple[float, float, float] = (0.15, 0.15, 0.15),
) -> torch.Tensor:
    """Render surfel point cloud using PyTorch3D's PointsRenderer.

    Uses alpha compositing with configurable points_per_pixel for proper
    depth-aware blending.

    Args:
        positions: Surfel 3D positions [N, 3].
        colors: Surfel RGB colors [N, 3] in [0,1] (sRGB).
        cameras: PyTorch3D cameras object.
        resolution: Render resolution.
        radius: Per-point radius. If None, auto-computed from point density.
        points_per_pixel: Max overlapping points composited per pixel.
        bg_color: Background color RGB.

    Returns:
        Rendered image [H, W, 3] in [0,1].
    """
    from pytorch3d.renderer import (
        NormWeightedCompositor,
        PointsRasterizationSettings,
        PointsRasterizer,
        PointsRenderer,
    )
    from pytorch3d.structures import Pointclouds

    device = positions.device

    if radius is None:
        # Estimate radius from mean nearest-neighbor distance in world space,
        # then convert to NDC space for PyTorch3D's rasterizer.
        n_sample = min(5000, positions.shape[0])
        idx = torch.randperm(positions.shape[0], device=device)[:n_sample]
        sample = positions[idx]
        dists = torch.cdist(sample[:500], sample)
        dists[:, :500].fill_diagonal_(float("inf"))
        nn_dist = dists.min(dim=1).values.median().item()
        world_radius = nn_dist * 1.5  # overlap factor

        # Convert world → NDC: radius_ndc ≈ world_radius * focal_length / distance
        # Then scale by resolution to get pixel-scale radius, and convert back.
        # PyTorch3D radius is in NDC where the image spans [-1, 1].
        cam_T = cameras.T[0]  # [3]
        cam_dist = cam_T.norm().item()
        import math

        fov_rad = math.radians(cameras.fov[0].item())
        focal = 1.0 / math.tan(fov_rad / 2.0)

        # Projected size in NDC
        ndc_radius = world_radius * focal / cam_dist

        # Ensure minimum pixel coverage: at least 4px splat radius
        min_ndc_radius = 4.0 * 2.0 / resolution  # 4 pixels in NDC
        radius = max(ndc_radius, min_ndc_radius)

        print(
            f"  Auto radius: world={world_radius:.6f}, ndc={ndc_radius:.4f}, "
            f"final={radius:.4f} (nn={nn_dist:.6f}, dist={cam_dist:.2f})"
        )

    point_cloud = Pointclouds(
        points=[positions],
        features=[colors],
    )

    raster_settings = PointsRasterizationSettings(
        image_size=resolution,
        radius=radius,
        points_per_pixel=points_per_pixel,
        bin_size=0,  # naive rasterization — avoids overflow with millions of points
    )

    rasterizer = PointsRasterizer(cameras=cameras, raster_settings=raster_settings)
    compositor = NormWeightedCompositor(
        background_color=bg_color,
    )
    renderer = PointsRenderer(rasterizer=rasterizer, compositor=compositor)

    images = renderer(point_cloud)  # [1, H, W, 4]
    return images[0, :, :, :3]  # [H, W, 3]


def render_surfel_multiview_grid_pytorch3d(
    positions: torch.Tensor,
    colors: torch.Tensor,
    resolution: int = 512,
    azimuths: list[float] | None = None,
    radius: float | None = None,
    points_per_pixel: int = 8,
) -> np.ndarray:
    """Render surfel point cloud from 8 orbit views using PyTorch3D.

    Returns:
        np.ndarray [2*res, 4*res, 3] uint8.
    """
    if azimuths is None:
        azimuths = [0, 45, 90, 135, 180, 225, 270, 315]

    labels = [
        "Front",
        "Front-R",
        "Right",
        "Back-R",
        "Back",
        "Back-L",
        "Left",
        "Front-L",
    ]

    device = positions.device

    # Compute center and distance
    v_min = positions.min(dim=0).values
    v_max = positions.max(dim=0).values
    center = ((v_min + v_max) / 2).cpu().tolist()
    extent = (v_max - v_min).cpu()
    distance = max(extent[0], extent[1], extent[2]).item() * 2.5

    renders = []

    for az, label in zip(azimuths, labels):
        cameras = make_orbit_camera_pytorch3d(
            center,
            distance,
            az,
            elevation_deg=15,
            fov_deg=25,
            resolution=resolution,
            device=device,
        )
        rendered = render_surfels_pytorch3d(
            positions,
            colors,
            cameras,
            resolution=resolution,
            radius=radius,
            points_per_pixel=points_per_pixel,
        )
        rendered_np = (rendered.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
        rendered_np = _add_label(rendered_np, label)
        renders.append(rendered_np)

    rows, cols = 2, 4
    grid = np.zeros((rows * resolution, cols * resolution, 3), dtype=np.uint8)
    for i, r in enumerate(renders):
        row, col = divmod(i, cols)
        y, x = row * resolution, col * resolution
        grid[y : y + resolution, x : x + resolution] = r

    return grid


def save_render(image: np.ndarray, path: str | Path):
    """Save rendered image (uint8 numpy array) to file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
