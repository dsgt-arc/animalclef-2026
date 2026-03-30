"""Single turtle: project pixels onto mesh, re-render from multiple views.

Shows one turtle image projected onto the learned canonical mesh,
then re-rendered from several viewpoints using the sharp pixel texture
(not the smooth MLP texture).

Usage: sbatch jobs/run-script.sbatch scripts/single_turtle_multiview.py
"""

from __future__ import annotations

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
from model.render.renderutils import xfm_points  # noqa: E402
from model.render import util as render_util  # noqa: E402

CKPT_PATH = exp_root / "artifacts/models/turtle-constrained/checkpoint50000.pth"
OUTPUT_DIR = exp_root / "artifacts/exploration/constrained_renders"
PADDED_DATA = exp_root / "artifacts/magicpony-data-padded/train"

# Pick a turtle with clear scute patterns
# t002 from the same-identity test — use the left view
SAMPLE_NAME = "t002_AyPUCFEHdl_24"


def load_model():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from turtle_reid.model import build_turtle_model

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(fauna_root / "config"), version_base=None):
        cfg = compose(config_name="train_turtle_constrained")

    model = build_turtle_model(cfg.model)
    model.to("cuda")
    model.set_eval()

    ckpt = torch.load(str(CKPT_PATH), map_location="cuda", weights_only=False)
    model.load_model_state(ckpt)
    return model


def predict_pose(model, padded_img, padded_mask):
    """Run model forward pass to get predicted pose and shape."""
    img_tensor = torch.tensor(padded_img, dtype=torch.float32, device="cuda")
    img_tensor = img_tensor.permute(2, 0, 1) / 255.0
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 256, 256)

    with torch.no_grad():
        prior_shape, dino_net = model.netBase(total_iter=50000, is_training=False)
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
    return prior_shape, shape, pose, mvp, w2c, campos, texture, im_features


def project_pixels_to_uv(model, shape, mvp, padded_img, padded_mask, mesh_uvs):
    """Rasterize mesh from predicted pose and map image pixels to UV space."""
    if model.glctx is None:
        model.glctx = dr.RasterizeGLContext()

    deformed_verts = shape.v_pos[0]
    deformed_faces = shape.t_pos_idx[0]

    v_pos_clip = xfm_points(deformed_verts.unsqueeze(0), mvp, use_python=True)
    rast, _ = dr.rasterize(
        model.glctx, v_pos_clip.float().contiguous(), deformed_faces.int().contiguous(), (256, 256)
    )

    visible = rast[0, :, :, 3].long() - 1 >= 0

    # Interpolate UV at each pixel
    interp_uvs, _ = dr.interpolate(
        mesh_uvs.unsqueeze(0).float().contiguous(), rast, deformed_faces.int().contiguous()
    )
    interp_uvs = interp_uvs[0]  # (H, W, 2)

    img_float = torch.tensor(padded_img, dtype=torch.float32, device="cuda") / 255.0
    mask_bool = torch.tensor(padded_mask > 127, device="cuda")
    fg_visible = visible & mask_bool

    UV_SIZE = 512
    fg_pixel_uvs = interp_uvs[fg_visible]
    fg_uv_x = (fg_pixel_uvs[:, 0] * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)
    fg_uv_y = ((1 - fg_pixel_uvs[:, 1]) * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)
    fg_pixels = img_float[fg_visible]

    uv_texture = torch.zeros(UV_SIZE, UV_SIZE, 3, device="cuda")
    uv_count = torch.zeros(UV_SIZE, UV_SIZE, 1, device="cuda")
    uv_texture.index_put_((fg_uv_y, fg_uv_x), fg_pixels, accumulate=True)
    uv_count.index_put_(
        (fg_uv_y, fg_uv_x),
        torch.ones(len(fg_uv_y), 1, device="cuda"),
        accumulate=True,
    )
    uv_count = uv_count.clamp(min=1)
    uv_texture = uv_texture / uv_count
    uv_mask = uv_count.squeeze(-1) > 0

    n_fg = fg_visible.sum().item()
    coverage = uv_mask.sum().item() / uv_mask.numel()
    print(f"  Projected {n_fg} pixels, UV coverage: {coverage:.1%}")

    return uv_texture, uv_mask  # stay on GPU


def render_from_pose(model, shape, texture, mvp, w2c, campos, prior_shape, im_features):
    """Render using model's MLP texture (the fuzzy render)."""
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
    return rendered[0][0, :3].permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def render_uv_textured(model, shape, mvp, mesh_uvs, uv_texture):
    """Render the mesh with the pixel UV texture (sharp render).

    Uses nvdiffrast to rasterize, interpolate UVs, and sample the UV texture map.
    """
    if model.glctx is None:
        model.glctx = dr.RasterizeGLContext()

    deformed_verts = shape.v_pos[0]
    deformed_faces = shape.t_pos_idx[0]

    v_pos_clip = xfm_points(deformed_verts.unsqueeze(0), mvp, use_python=True)
    rast, _ = dr.rasterize(
        model.glctx, v_pos_clip.float().contiguous(), deformed_faces.int().contiguous(), (256, 256)
    )

    # Interpolate UVs
    interp_uvs, _ = dr.interpolate(
        mesh_uvs.unsqueeze(0).float().contiguous(), rast, deformed_faces.int().contiguous()
    )  # (1, H, W, 2)

    # Sample UV texture using grid_sample
    # uv_texture is (UV_SIZE, UV_SIZE, 3) → (1, 3, UV_SIZE, UV_SIZE) for grid_sample
    tex = uv_texture.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H_uv, W_uv)

    # Convert UV coords to grid_sample format: [-1, 1]
    grid = interp_uvs.clone()  # (1, H, W, 2)
    grid[..., 0] = grid[..., 0] * 2 - 1  # u: [0,1] → [-1,1]
    grid[..., 1] = -(grid[..., 1] * 2 - 1)  # v: [0,1] → [1,-1] (flip y)

    sampled = torch.nn.functional.grid_sample(
        tex, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )  # (1, 3, H, W)

    # Mask out background
    mask = (rast[..., 3:] > 0).float().permute(0, 3, 1, 2)  # (1, 1, H, W)
    result = sampled * mask + (1 - mask)  # white background

    return result[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def make_camera(azim_deg, elev_deg, model):
    """Create mvp/w2c/campos for a fixed viewpoint."""
    azim = math.radians(azim_deg)
    elev = math.radians(elev_deg)

    cam_dist = model.netInstance.cfg_pose.cam_pos_z_offset
    cx = cam_dist * math.cos(elev) * math.sin(azim)
    cy = cam_dist * math.sin(elev)
    cz = -cam_dist * math.cos(elev) * math.cos(azim)

    cam_pos = torch.tensor([[cx, cy, cz]], dtype=torch.float32, device="cuda")
    forward = -cam_pos / cam_pos.norm()
    up = torch.tensor([[0.0, 1.0, 0.0]], device="cuda")
    right = torch.cross(forward, up)
    right = right / (right.norm() + 1e-8)
    up = torch.cross(right, forward)

    R = torch.stack([right[0], up[0], -forward[0]], dim=0)
    t = -R @ cam_pos[0]

    w2c = torch.eye(4, device="cuda").unsqueeze(0)
    w2c[0, :3, :3] = R
    w2c[0, :3, 3] = t

    fov_rad = model.netInstance.cfg_pose.fov / 180 * math.pi
    proj = render_util.perspective(fov_rad, 1.0, 0.1, 1000.0).unsqueeze(0).cuda()
    mvp = torch.bmm(proj, w2c)

    return mvp, w2c, cam_pos


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading model...")
    model = load_model()

    # Load sample
    padded_dir = PADDED_DATA / SAMPLE_NAME
    padded_img = np.array(Image.open(padded_dir / "rgb.png").convert("RGB"))
    padded_mask = np.array(Image.open(padded_dir / "mask.png"))
    print(f"Sample: {SAMPLE_NAME}")
    print(f"  Image: {padded_img.shape}, Mask: {padded_mask.shape}")

    # Predict pose
    print("Predicting pose...")
    prior_shape, shape, pose, mvp, w2c, campos, texture, im_features = predict_pose(
        model, padded_img, padded_mask
    )

    # Create cylindrical UV mapping
    verts = prior_shape.v_pos[0]
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    u = torch.atan2(x, z) / (2 * math.pi) + 0.5
    v = (y - y.min()) / (y.max() - y.min() + 1e-8)
    mesh_uvs = torch.stack([u, v], dim=-1).to("cuda")

    # Project pixels
    print("Projecting pixels to UV...")
    uv_texture, uv_mask = project_pixels_to_uv(model, shape, mvp, padded_img, padded_mask, mesh_uvs)

    # Render from predicted pose: MLP (fuzzy) vs pixel (sharp)
    print("Rendering from predicted pose...")
    mlp_render = render_from_pose(model, shape, texture, mvp, w2c, campos, prior_shape, im_features)
    pixel_render_same = render_uv_textured(model, shape, mvp, mesh_uvs, uv_texture)

    # Render pixel-textured mesh from multiple novel viewpoints
    novel_views = [
        ("Same pose", None),  # use predicted pose
        ("Front", (0, 0)),
        ("Left", (90, 0)),
        ("Right", (-90, 0)),
        ("3/4 Left", (45, 15)),
        ("3/4 Right", (-45, 15)),
        ("Top", (0, 60)),
        ("Back", (180, 0)),
    ]

    print("Rendering novel views...")
    novel_renders = []
    for name, angles in novel_views:
        if angles is None:
            novel_renders.append((name, pixel_render_same))
        else:
            azim, elev = angles
            novel_mvp, novel_w2c, novel_campos = make_camera(azim, elev, model)
            img = render_uv_textured(model, shape, novel_mvp, mesh_uvs, uv_texture)
            novel_renders.append((name, img))
            print(f"  {name}: done")

    # ---- Plot ----
    # Row 1: Original | MLP render | Pixel render (same pose) | UV texture
    # Row 2-3: 8 novel viewpoints (pixel texture)
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        f"Single Turtle ({SAMPLE_NAME}): Pixel Projection → Multi-View", fontsize=16, y=0.98
    )

    # Row 1
    ax1 = fig.add_subplot(3, 4, 1)
    ax1.imshow(padded_img)
    ax1.set_title("Input image", fontsize=11)
    ax1.axis("off")

    ax2 = fig.add_subplot(3, 4, 2)
    ax2.imshow(mlp_render)
    ax2.set_title("MLP texture (fuzzy)", fontsize=11)
    ax2.axis("off")

    ax3 = fig.add_subplot(3, 4, 3)
    ax3.imshow(pixel_render_same)
    ax3.set_title("Pixel texture (sharp)", fontsize=11)
    ax3.axis("off")

    ax4 = fig.add_subplot(3, 4, 4)
    uv_vis = uv_texture.cpu().numpy()
    # Brighten for visibility
    uv_vis = np.clip(uv_vis * 2.0, 0, 1)
    ax4.imshow(uv_vis)
    ax4.set_title("UV texture map (2× bright)", fontsize=11)
    ax4.axis("off")

    # Rows 2-3: novel views
    for i, (name, img) in enumerate(novel_renders):
        ax = fig.add_subplot(3, 4, 5 + i)
        ax.imshow(img)
        ax.set_title(name, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "single_turtle_multiview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")

    # ---- Also save a zoomed MLP vs pixel comparison ----
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
    fig2.suptitle(f"MLP Texture vs Pixel Texture — {SAMPLE_NAME}", fontsize=14)

    axes2[0].imshow(padded_img)
    axes2[0].set_title("Original photo")
    axes2[0].axis("off")

    axes2[1].imshow(mlp_render)
    axes2[1].set_title("MLP texture render\n(smooth, no scute detail)")
    axes2[1].axis("off")

    axes2[2].imshow(pixel_render_same)
    axes2[2].set_title("Pixel projection render\n(sharp, real scute patterns)")
    axes2[2].axis("off")

    plt.tight_layout()
    fig2.savefig(OUTPUT_DIR / "mlp_vs_pixel_comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR / 'mlp_vs_pixel_comparison.png'}")

    print("\nDone!")


if __name__ == "__main__":
    main()
