"""Render dome mesh with pixel projection using an early checkpoint.

Loads the quarter-dome model from the latest available checkpoint,
predicts pose for a sample turtle, projects pixels, and renders
from multiple viewpoints.

Usage: sbatch jobs/run-script.sbatch scripts/render_dome_projection.py
"""

from __future__ import annotations

import glob
import math
import os
import sys
from pathlib import Path

exp_root = Path(__file__).parents[1]
repo_root = exp_root.parents[3]
fauna_root = repo_root / "vendor" / "3DAnimals"

sys.path.insert(0, str(exp_root / "src"))
sys.path.insert(0, str(fauna_root))
os.chdir(fauna_root)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import nvdiffrast.torch as dr  # noqa: E402
from model.render import util as render_util  # noqa: E402
from model.render.renderutils import xfm_points  # noqa: E402

OUTPUT_DIR = exp_root / "artifacts/exploration/constrained_renders"
PADDED_DATA = exp_root / "artifacts/magicpony-data-padded/train"

# Find latest dome checkpoint (check v2 first, then v1)
dome_ckpts = sorted(
    glob.glob(str(exp_root / "artifacts/models/turtle-dome-v2/checkpoint*.pth"))
) or sorted(glob.glob(str(exp_root / "artifacts/models/turtle-dome/checkpoint*.pth")))
CKPT_PATH = dome_ckpts[-1] if dome_ckpts else None

SAMPLE_NAME = "t002_AyPUCFEHdl_24"
UV_SIZE = 512


def load_model():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from turtle_reid.model import build_turtle_model

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(fauna_root / "config"), version_base=None):
        cfg = compose(config_name="train_turtle_constrained")

    model = build_turtle_model(cfg.model, geometry="dome")
    model.to("cuda")
    model.set_eval()

    print(f"Loading checkpoint: {CKPT_PATH}")
    ckpt = torch.load(str(CKPT_PATH), map_location="cuda", weights_only=False)
    model.load_model_state(ckpt)

    print("\nLearned dome parameters:")
    model.netBase.netShape.print_params()
    return model


def make_camera(azim_deg, elev_deg, model):
    azim = math.radians(azim_deg)
    elev = math.radians(elev_deg)
    cam_dist = model.netInstance.cfg_pose.cam_pos_z_offset

    cx = cam_dist * math.cos(elev) * math.sin(azim)
    cy = cam_dist * math.sin(elev)
    cz = -cam_dist * math.cos(elev) * math.cos(azim)

    cam_pos = torch.tensor([[cx, cy, cz]], dtype=torch.float32, device="cuda")
    forward = -cam_pos / cam_pos.norm()
    up = torch.tensor([[0.0, 1.0, 0.0]], device="cuda")
    right = torch.linalg.cross(forward, up)
    right = right / (right.norm() + 1e-8)
    up = torch.linalg.cross(right, forward)

    R = torch.stack([right[0], up[0], -forward[0]], dim=0)
    t = -R @ cam_pos[0]

    w2c = torch.eye(4, device="cuda").unsqueeze(0)
    w2c[0, :3, :3] = R
    w2c[0, :3, 3] = t

    fov_rad = model.netInstance.cfg_pose.fov / 180 * math.pi
    proj = render_util.perspective(fov_rad, 1.0, 0.1, 1000.0).unsqueeze(0).cuda()
    mvp = torch.bmm(proj, w2c)
    return mvp


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if CKPT_PATH is None:
        print("No dome checkpoint found!")
        return

    print("Loading model...")
    model = load_model()

    glctx = dr.RasterizeGLContext()

    # Load sample
    padded_dir = PADDED_DATA / SAMPLE_NAME
    padded_img = np.array(Image.open(padded_dir / "rgb.png").convert("RGB"))
    padded_mask = np.array(Image.open(padded_dir / "mask.png"))
    print(f"\nSample: {SAMPLE_NAME}")

    # Forward pass: predict pose
    img_tensor = torch.tensor(padded_img, dtype=torch.float32, device="cuda")
    img_tensor = img_tensor.permute(2, 0, 1) / 255.0
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        prior_shape, _ = model.netBase(total_iter=50000, is_training=False)
        (
            shape,
            pose_raw,
            pose,
            mvp,
            w2c,
            campos,
            texture,
            im_features,
            deformation,
            arti_params,
            light,
            forward_aux,
        ) = model.netInstance(img_tensor, prior_shape, epoch=0, total_iter=50000, is_training=False)

    print(f"Camera position: {campos[0].cpu().numpy()}")
    print(f"Mesh: {shape.v_pos.shape[1]} verts, {shape.t_pos_idx.shape[1]} faces")

    deformed_verts = shape.v_pos[0]
    deformed_faces = shape.t_pos_idx[0]
    prior_verts = prior_shape.v_pos[0]

    # Create cylindrical UV on canonical mesh
    x, y, z = prior_verts[:, 0], prior_verts[:, 1], prior_verts[:, 2]
    u = torch.atan2(x, z) / (2 * math.pi) + 0.5
    v = (y - y.min()) / (y.max() - y.min() + 1e-8)
    mesh_uvs = torch.stack([u, v], dim=-1).to("cuda")

    # ---- Rasterize and project pixels ----
    v_pos_clip = xfm_points(deformed_verts.unsqueeze(0), mvp, use_python=True)
    rast, _ = dr.rasterize(
        glctx,
        v_pos_clip.float().contiguous(),
        deformed_faces.int().contiguous(),
        (256, 256),
    )

    visible = rast[0, :, :, 3].long() - 1 >= 0

    # Interpolate UVs and 3D positions
    interp_uvs, _ = dr.interpolate(
        mesh_uvs.unsqueeze(0).float().contiguous(),
        rast,
        deformed_faces.int().contiguous(),
    )
    interp_uvs = interp_uvs[0]

    interp_pos, _ = dr.interpolate(
        prior_verts.unsqueeze(0).float().contiguous(),
        rast,
        deformed_faces.int().contiguous(),
    )
    world_pos = interp_pos[0]

    # Project foreground pixels
    img_float = torch.tensor(padded_img, dtype=torch.float32, device="cuda") / 255.0
    mask_bool = torch.tensor(padded_mask > 127, device="cuda")
    fg_visible = visible & mask_bool

    fg_pixel_uvs = interp_uvs[fg_visible]
    fg_pixels = img_float[fg_visible]

    # Gaussian splatting: spread each pixel across a neighborhood of UV texels
    # instead of snapping to a single integer position
    splat_radius = 2  # pixels in UV space
    sigma = 1.0

    # Continuous UV positions
    uv_x_cont = fg_pixel_uvs[:, 0] * (UV_SIZE - 1)
    uv_y_cont = (1 - fg_pixel_uvs[:, 1]) * (UV_SIZE - 1)

    uv_texture = torch.zeros(UV_SIZE, UV_SIZE, 3, device="cuda")
    uv_weight = torch.zeros(UV_SIZE, UV_SIZE, 1, device="cuda")

    # For each offset in the splat kernel, scatter with Gaussian weight
    for dy in range(-splat_radius, splat_radius + 1):
        for dx in range(-splat_radius, splat_radius + 1):
            # Target texel positions
            tx = (uv_x_cont + dx).long().clamp(0, UV_SIZE - 1)
            ty = (uv_y_cont + dy).long().clamp(0, UV_SIZE - 1)

            # Gaussian weight based on distance from continuous position
            dist_sq = (uv_x_cont - tx.float()) ** 2 + (uv_y_cont - ty.float()) ** 2
            w = torch.exp(-dist_sq / (2 * sigma**2)).unsqueeze(-1)  # (N, 1)

            uv_texture.index_put_((ty, tx), fg_pixels * w, accumulate=True)
            uv_weight.index_put_((ty, tx), w, accumulate=True)

    uv_weight = uv_weight.clamp(min=1e-6)
    uv_texture = uv_texture / uv_weight
    uv_mask = uv_weight.squeeze(-1) > 1e-5

    n_vis = visible.sum().item()
    n_fg = fg_visible.sum().item()
    print(f"Rasterized: {n_vis} visible, {n_fg} fg pixels")
    print(f"UV coverage: {uv_mask.sum().item() / uv_mask.numel():.1%}")

    # ---- MLP render for comparison ----
    with torch.no_grad():
        rendered = model.render(
            ["shaded"],
            shape,
            texture,
            mvp,
            w2c,
            campos,
            (256, 256),
            background="white",
            im_features=im_features,
            prior_shape=prior_shape,
            two_sided_shading=True,
            num_frames=1,
        )
    mlp_render = rendered[0][0, :3].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    # ---- Re-render pixel texture from novel views ----
    def render_pixel_textured(view_mvp):
        vp = xfm_points(deformed_verts.unsqueeze(0), view_mvp, use_python=True)
        r, _ = dr.rasterize(
            glctx,
            vp.float().contiguous(),
            deformed_faces.int().contiguous(),
            (256, 256),
        )
        iuvs, _ = dr.interpolate(
            mesh_uvs.unsqueeze(0).float().contiguous(),
            r,
            deformed_faces.int().contiguous(),
        )
        tex = uv_texture.permute(2, 0, 1).unsqueeze(0)
        grid = iuvs.clone()
        grid[..., 0] = grid[..., 0] * 2 - 1
        grid[..., 1] = -(grid[..., 1] * 2 - 1)
        sampled = torch.nn.functional.grid_sample(
            tex,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        mask = (r[..., 3:] > 0).float().permute(0, 3, 1, 2)
        result = sampled * mask + (1 - mask)
        return result[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    # ---- Diagnostic plot ----
    from scipy.ndimage import binary_dilation

    ckpt_name = Path(CKPT_PATH).stem

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f"Quarter-Dome Projection — {SAMPLE_NAME} ({ckpt_name})", fontsize=16)

    # Row 1: Input | Overlay | MLP render | Pixel render (same pose)
    axes[0, 0].imshow(padded_img)
    axes[0, 0].set_title("Input image")
    axes[0, 0].axis("off")

    overlay = padded_img.copy().astype(np.float32) / 255.0
    mesh_mask = visible.cpu().numpy()
    contour = binary_dilation(mesh_mask, iterations=1) & ~mesh_mask
    overlay[contour] = [1, 0, 0]
    overlay[mesh_mask] = overlay[mesh_mask] * 0.7 + np.array([0, 0.3, 0]) * 0.3
    axes[0, 1].imshow(overlay)
    axes[0, 1].set_title(f"Dome overlay ({n_vis} px)")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(mlp_render)
    axes[0, 2].set_title("MLP texture (smooth)")
    axes[0, 2].axis("off")

    pixel_same = render_pixel_textured(mvp)
    axes[0, 3].imshow(pixel_same)
    axes[0, 3].set_title("Pixel texture (same pose)")
    axes[0, 3].axis("off")

    # Row 2: Depth map | 3/4 right | Front | Top
    depth = world_pos[:, :, 2].cpu().numpy()
    depth[~mesh_mask] = np.nan
    im = axes[1, 0].imshow(depth, cmap="viridis")
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046)
    axes[1, 0].set_title("World-space Z depth")
    axes[1, 0].axis("off")

    for idx, (name, azim, elev) in enumerate(
        [
            ("3/4 Front-Left", -135, 15),
            ("Front", 180, 0),
            ("Top", 180, 60),
        ]
    ):
        img = render_pixel_textured(make_camera(azim, elev, model))
        axes[1, idx + 1].imshow(img)
        axes[1, idx + 1].set_title(f"Novel view: {name}")
        axes[1, idx + 1].axis("off")
        print(f"  {name}: done")

    plt.tight_layout()
    out_path = OUTPUT_DIR / f"dome_projection_{ckpt_name}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")

    # ---- Full multiview grid ----
    novel_views = [
        ("Same pose", None),
        ("Front", (180, 0)),
        ("Left", (-90, 0)),
        ("Right", (90, 0)),
        ("3/4 Front-Left", (-135, 15)),
        ("3/4 Front-Right", (135, 15)),
        ("Top", (180, 60)),
        ("Back", (0, 0)),
    ]

    fig2, axes2 = plt.subplots(2, 4, figsize=(20, 10))
    fig2.suptitle(
        f"Quarter-Dome Pixel Texture Multi-View — {SAMPLE_NAME} ({ckpt_name})",
        fontsize=16,
    )

    for i, (name, angles) in enumerate(novel_views):
        if angles is None:
            img = pixel_same
        else:
            img = render_pixel_textured(make_camera(angles[0], angles[1], model))
        ax = axes2[i // 4, i % 4]
        ax.imshow(img)
        ax.set_title(name)
        ax.axis("off")
        print(f"  {name}: done")

    plt.tight_layout()
    out2 = OUTPUT_DIR / f"dome_multiview_{ckpt_name}.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    print(f"Saved: {out2}")

    print("\nDone!")


if __name__ == "__main__":
    main()
