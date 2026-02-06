#!/usr/bin/env python
"""Render composite UV texture back onto mesh from multiple viewpoints.

Creates a single image showing the textured animal from 8 angles
arranged in a 2x4 grid. Supports multiple compositing strategies.

Usage:
    python scripts/render_multiview.py \
        --hybrid-dir artifacts/fauna_outputs_hybrid/lynx_006/ \
        --prepared-dir artifacts/prepared/lynx_006/ \
        --checkpoint /path/to/pretrained_fauna.pth \
        --output artifacts/fauna_outputs_hybrid/lynx_006/MULTIVIEW.png \
        --blend median
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Compositing strategies
# ---------------------------------------------------------------------------

SKIP_PREFIXES = frozenset(
    {"COMPOSITE", "UNION", "UV_reference", "COMPARISON", "SOURCE", "MULTIVIEW"}
)


def _load_textures(uv_dir: Path):
    """Load all per-image UV textures and visibility masks."""
    uv_files = sorted(uv_dir.glob("*_uv.png"))
    vis_files = sorted(uv_dir.glob("*_vis.png"))
    uv_files = [
        f for f in uv_files if not any(f.name.startswith(s) for s in SKIP_PREFIXES)
    ]
    vis_files = [
        f for f in vis_files if not any(f.name.startswith(s) for s in SKIP_PREFIXES)
    ]

    textures, masks = [], []
    for uv_f, vis_f in zip(uv_files, vis_files):
        uv = torch.from_numpy(np.array(Image.open(uv_f)).astype(np.float32) / 255.0)
        vis = torch.from_numpy(np.array(Image.open(vis_f)).astype(np.float32) / 255.0)
        textures.append(uv)  # [H, W, 3]
        masks.append(vis)  # [H, W]
    return textures, masks


def composite_mean(uv_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Visibility-weighted mean composite."""
    textures, masks = _load_textures(uv_dir)
    print(f"Mean compositing {len(textures)} textures...")

    weighted_sum = torch.zeros_like(textures[0])
    weight_sum = torch.zeros(textures[0].shape[:2] + (1,))

    for tex, vis in zip(textures, masks):
        v = vis.unsqueeze(-1)
        weighted_sum += tex * v
        weight_sum += v

    composite = weighted_sum / (weight_sum + 1e-8)
    coverage = (weight_sum > 0.5).squeeze(-1).float()
    # Zero out pixels with no coverage
    composite = composite * coverage.unsqueeze(-1)
    print(f"  Coverage: {100 * coverage.mean().item():.1f}%")
    return composite, coverage


def composite_median(uv_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel median across visible views (robust to lighting outliers)."""
    textures, masks = _load_textures(uv_dir)
    print(f"Median compositing {len(textures)} textures...")

    H, W, C = textures[0].shape

    # Stack all textures and masks
    tex_stack = torch.stack(textures)  # [N, H, W, 3]
    vis_stack = torch.stack(masks)  # [N, H, W]

    # For each pixel, take the median of visible observations
    composite = torch.zeros(H, W, C)
    coverage = torch.zeros(H, W)

    # Process in row chunks to manage memory
    for y in range(H):
        vis_row = vis_stack[:, y, :]  # [N, W]
        tex_row = tex_stack[:, y, :]  # [N, W, 3]

        for x in range(W):
            valid = vis_row[:, x] > 0.5  # [N]
            n_valid = valid.sum().item()
            if n_valid == 0:
                continue

            coverage[y, x] = 1.0
            valid_colors = tex_row[valid, x, :]  # [n_valid, 3]
            composite[y, x] = valid_colors.median(dim=0).values

    print(f"  Coverage: {100 * coverage.mean().item():.1f}%")
    return composite, coverage


def composite_sharpest(uv_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel selection of the sharpest view (max local Laplacian variance)."""
    textures, masks = _load_textures(uv_dir)
    print(f"Sharpest-view compositing {len(textures)} textures...")

    H, W, C = textures[0].shape

    # Compute per-image sharpness maps (Laplacian variance)
    laplacian_kernel = torch.tensor(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32
    ).view(1, 1, 3, 3)

    sharpness_maps = []
    for tex in textures:
        # Convert to grayscale [1, 1, H, W]
        gray = 0.299 * tex[:, :, 0] + 0.587 * tex[:, :, 1] + 0.114 * tex[:, :, 2]
        gray = gray.unsqueeze(0).unsqueeze(0)

        # Laplacian response
        lap = F.conv2d(gray, laplacian_kernel, padding=1)

        # Local variance (7x7 window)
        window = 7
        ones = torch.ones(1, 1, window, window) / (window * window)
        local_mean = F.conv2d(lap, ones, padding=window // 2)
        local_sq_mean = F.conv2d(lap**2, ones, padding=window // 2)
        local_var = (local_sq_mean - local_mean**2).clamp(min=0)

        sharpness_maps.append(local_var.squeeze())  # [H, W]

    # Stack
    tex_stack = torch.stack(textures)  # [N, H, W, 3]
    vis_stack = torch.stack(masks)  # [N, H, W]
    sharp_stack = torch.stack(sharpness_maps)  # [N, H, W]

    # Mask out non-visible pixels' sharpness
    sharp_stack = sharp_stack * (vis_stack > 0.5).float()
    # Set non-visible to -1 so they're never selected
    sharp_stack[vis_stack < 0.5] = -1.0

    # For each pixel, pick the view with highest sharpness
    best_view = sharp_stack.argmax(dim=0)  # [H, W]
    coverage = (vis_stack > 0.5).any(dim=0).float()  # [H, W]

    # Gather the best texture per pixel
    # best_view [H, W] → index into tex_stack [N, H, W, 3]
    idx = best_view.unsqueeze(0).unsqueeze(-1).expand(1, H, W, C)  # [1, H, W, 3]
    composite = tex_stack.gather(0, idx).squeeze(0)  # [H, W, 3]

    # Zero out uncovered pixels
    composite = composite * coverage.unsqueeze(-1)

    print(f"  Coverage: {100 * coverage.mean().item():.1f}%")
    return composite, coverage


BLEND_METHODS = {
    "mean": composite_mean,
    "median": composite_median,
    "sharpest": composite_sharpest,
}


# ---------------------------------------------------------------------------
# Camera & rendering
# ---------------------------------------------------------------------------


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
    s = torch.cross(f, up)
    if s.norm() < 1e-6:
        up = torch.tensor([0.0, 0.0, 1.0])
        s = torch.cross(f, up)
    s = s / s.norm()
    u = torch.cross(s, f)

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
    proj[1, 1] = -f_val  # Negate Y → top of image = +Y (head)
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = 2 * far * near / (near - far)
    proj[3, 2] = -1.0

    return proj @ view


def render_textured_view(
    mesh,
    composite: torch.Tensor,
    v_min: torch.Tensor,
    v_max: torch.Tensor,
    ctx,
    mvp: torch.Tensor,
    resolution: tuple[int, int],
) -> torch.Tensor:
    """Render mesh with composite texture from one viewpoint."""
    import nvdiffrast.torch as dr

    from lynx_stitching.inference.uv_extract import positions_to_cylindrical_uv

    device = mesh.v_pos.device

    v_h = torch.cat([mesh.v_pos, torch.ones_like(mesh.v_pos[..., :1])], dim=-1)
    mvp_dev = mvp.unsqueeze(0).to(device)
    v_clip = torch.bmm(v_h, mvp_dev.transpose(-1, -2)).float()

    rast, _ = dr.rasterize(ctx, v_clip, mesh.t_pos_idx[0].int(), resolution)
    visible = rast[..., -1] > 0

    pos, _ = dr.interpolate(mesh.v_pos.contiguous(), rast, mesh.t_pos_idx[0].int())

    render = torch.full((1, *resolution, 3), 0.15, device=device)

    if visible.any():
        vis_pos = pos[visible]
        cyl_uv = positions_to_cylindrical_uv(vis_pos, v_min, v_max)

        grid = (cyl_uv * 2 - 1).unsqueeze(0).unsqueeze(1)
        comp_input = composite.permute(2, 0, 1).unsqueeze(0)
        sampled = F.grid_sample(
            comp_input, grid, mode="bilinear", align_corners=True, padding_mode="border"
        )
        colors = sampled[0, :, 0, :].T
        render[visible] = colors

    return render[0]


def add_label(img_np: np.ndarray, label: str) -> np.ndarray:
    """Add text label to top-left of image."""
    from PIL import ImageDraw

    img = Image.fromarray(img_np)
    draw = ImageDraw.Draw(img)
    draw.text((6, 6), label, fill=(0, 0, 0))
    draw.text((5, 5), label, fill=(255, 255, 255))
    return np.array(img)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Render composite multiview")
    parser.add_argument("--hybrid-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument(
        "--blend",
        choices=list(BLEND_METHODS.keys()),
        default="sharpest",
        help="Compositing strategy (default: sharpest)",
    )
    args = parser.parse_args()

    # 1. Make composites with all strategies for comparison
    blend_fn = BLEND_METHODS[args.blend]
    composite, coverage = blend_fn(args.hybrid_dir)

    # Save composite
    comp_path = args.hybrid_dir / f"COMPOSITE_{args.blend}.png"
    comp_img = (composite.clamp(0, 1).numpy() * 255).astype(np.uint8)
    Image.fromarray(comp_img).save(comp_path)
    print(f"Saved {args.blend} composite to {comp_path}")

    # 2. Load Fauna, get a reference mesh
    from lynx_stitching.inference import FaunaInference

    print(f"Loading Fauna from {args.checkpoint}...")
    fauna = FaunaInference(args.checkpoint)

    rgb_files = sorted(args.prepared_dir.glob("*_rgb.png"))
    print(f"Loading reference mesh from {rgb_files[0].name}...")
    image = fauna.load_image(rgb_files[0])
    outputs = fauna.infer(image)
    mesh = outputs["shape"]

    v_pos = mesh.v_pos[0]
    v_min = v_pos.min(dim=0)[0]
    v_max = v_pos.max(dim=0)[0]
    center = ((v_min + v_max) / 2).cpu().tolist()
    extent = (v_max - v_min).cpu()
    distance = max(extent[0], extent[1], extent[2]).item() * 2.5

    print(
        f"Mesh: {v_pos.shape[0]} vertices, center={[f'{c:.3f}' for c in center]}, distance={distance:.3f}"
    )

    # 3. Render from 8 viewpoints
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

    res = (args.resolution, args.resolution)
    composite_gpu = composite.to(v_pos.device)

    renders = []
    for az, label in zip(azimuths, labels):
        print(f"  Rendering {label} ({az} deg)...")
        mvp = make_orbit_mvp(center, distance, az, elevation_deg=15, fov_deg=25)
        rendered = render_textured_view(
            mesh, composite_gpu, v_min, v_max, fauna.ctx, mvp, res
        )
        rendered_np = (rendered.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
        rendered_np = add_label(rendered_np, label)
        renders.append(rendered_np)

    # 4. Combine into 2x4 grid
    rows, cols = 2, 4
    grid = np.zeros((rows * res[0], cols * res[1], 3), dtype=np.uint8)
    for i, rendered_np in enumerate(renders):
        r, c = divmod(i, cols)
        y, x = r * res[0], c * res[1]
        grid[y : y + res[0], x : x + res[1]] = rendered_np

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(args.output)
    print(f"Saved multiview render ({args.blend}) to {args.output}")


if __name__ == "__main__":
    main()
