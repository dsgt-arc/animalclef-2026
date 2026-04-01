"""Render gallery for v5: vanilla MagicPony + orientation supervision.

Shows: input | SAM mask | mesh overlay | MLP render | pixel texture (same pose) | pixel texture (3/4 view)
One row per turtle, sampling across orientations.

Usage: sbatch jobs/run-script.sbatch scripts/render_v5_gallery.py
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

import nvdiffrast.torch as dr  # noqa: E402
from model.render import util as render_util  # noqa: E402
from model.render.renderutils import xfm_points  # noqa: E402

OUTPUT_DIR = exp_root / "artifacts/exploration/v5_renders"
PADDED_DATA = exp_root / "artifacts/magicpony-data-padded/train"
METADATA = Path("~/scratch/animalclef-2026/data/animal-clef-2026/metadata.csv").expanduser()
CKPT_PATH = exp_root / "artifacts/models/magicpony-orient/checkpoint50000.pth"

UV_SIZE = 512


def load_model():
    """Load vanilla MagicPony model (free-form SDF, no constrained geometry)."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from model import build_model

    # v5 used train_turtle_constrained as base config (defaults to model: magicpony)
    # with overrides — same as training script
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(fauna_root / "config"), version_base=None):
        cfg = compose(config_name="train_turtle_constrained")

    model = build_model(cfg.model)
    model.to("cuda")
    model.set_eval()

    ckpt = torch.load(str(CKPT_PATH), map_location="cuda", weights_only=False)
    model.load_model_state(ckpt)
    print(f"Loaded: {CKPT_PATH}")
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
    return torch.bmm(proj, w2c)


def process_sample(model, glctx, padded_img, padded_mask):
    """Run full pipeline for one image: predict pose, project pixels, render."""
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

    deformed_verts = shape.v_pos[0]
    deformed_faces = shape.t_pos_idx[0]
    prior_verts = prior_shape.v_pos[0]

    # Cylindrical UV on canonical mesh
    x, y, z = prior_verts[:, 0], prior_verts[:, 1], prior_verts[:, 2]
    u = torch.atan2(x, z) / (2 * math.pi) + 0.5
    v = (y - y.min()) / (y.max() - y.min() + 1e-8)
    mesh_uvs = torch.stack([u, v], dim=-1).to("cuda")

    # Rasterize
    v_pos_clip = xfm_points(deformed_verts.unsqueeze(0), mvp, use_python=True)
    rast, _ = dr.rasterize(
        glctx,
        v_pos_clip.float().contiguous(),
        deformed_faces.int().contiguous(),
        (256, 256),
    )
    visible = rast[0, :, :, 3].long() - 1 >= 0

    # Interpolate UVs
    interp_uvs, _ = dr.interpolate(
        mesh_uvs.unsqueeze(0).float().contiguous(),
        rast,
        deformed_faces.int().contiguous(),
    )
    interp_uvs = interp_uvs[0]

    # Gaussian splat pixels to UV
    img_float = torch.tensor(padded_img, dtype=torch.float32, device="cuda") / 255.0
    mask_bool = torch.tensor(padded_mask > 127, device="cuda")
    fg_visible = visible & mask_bool

    fg_pixel_uvs = interp_uvs[fg_visible]
    fg_pixels = img_float[fg_visible]

    splat_radius = 2
    sigma = 1.0
    uv_x_cont = fg_pixel_uvs[:, 0] * (UV_SIZE - 1)
    uv_y_cont = (1 - fg_pixel_uvs[:, 1]) * (UV_SIZE - 1)

    uv_texture = torch.zeros(UV_SIZE, UV_SIZE, 3, device="cuda")
    uv_weight = torch.zeros(UV_SIZE, UV_SIZE, 1, device="cuda")

    for dy in range(-splat_radius, splat_radius + 1):
        for dx in range(-splat_radius, splat_radius + 1):
            tx = (uv_x_cont + dx).long().clamp(0, UV_SIZE - 1)
            ty = (uv_y_cont + dy).long().clamp(0, UV_SIZE - 1)
            dist_sq = (uv_x_cont - tx.float()) ** 2 + (uv_y_cont - ty.float()) ** 2
            w = torch.exp(-dist_sq / (2 * sigma**2)).unsqueeze(-1)
            uv_texture.index_put_((ty, tx), fg_pixels * w, accumulate=True)
            uv_weight.index_put_((ty, tx), w, accumulate=True)

    uv_weight = uv_weight.clamp(min=1e-6)
    uv_texture = uv_texture / uv_weight

    # Render functions
    def render_pixel(view_mvp):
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
            tex, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        mask = (r[..., 3:] > 0).float().permute(0, 3, 1, 2)
        result = sampled * mask + (1 - mask)
        return result[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    # MLP render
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

    # Overlay
    mesh_mask = visible.cpu().numpy()
    overlay = padded_img.copy().astype(np.float32) / 255.0
    contour = binary_dilation(mesh_mask, iterations=1) & ~mesh_mask
    overlay[contour] = [1, 0, 0]
    overlay[mesh_mask] = overlay[mesh_mask] * 0.7 + np.array([0, 0.3, 0]) * 0.3

    # Pixel renders
    pixel_same = render_pixel(mvp)
    pixel_34 = render_pixel(make_camera(-135, 15, model))

    sam_overlap = (mesh_mask & (padded_mask > 127)).sum()
    sam_total = (padded_mask > 127).sum()

    return {
        "overlay": overlay,
        "mlp_render": mlp_render,
        "pixel_same": pixel_same,
        "pixel_34": pixel_34,
        "mesh_mask": mesh_mask,
        "n_vis": visible.sum().item(),
        "n_fg": fg_visible.sum().item(),
        "overlap_pct": sam_overlap / max(sam_total, 1) * 100,
    }


def padded_sample_name(path_str):
    p = Path(path_str)
    return f"{p.parent.name}_{p.stem}"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Checkpoint: {CKPT_PATH}")
    if not CKPT_PATH.exists():
        print("ERROR: Checkpoint not found!")
        return

    model = load_model()
    glctx = dr.RasterizeGLContext()

    # Select samples: 2 per orientation for diversity
    df = pd.read_csv(METADATA)
    turtles = df[(df["dataset"] == "SeaTurtleID2022") & (df["split"] == "train")]

    orientations = ["left", "right", "topleft", "topright", "top"]
    samples = []

    for orient in orientations:
        subset = turtles[turtles["orientation"] == orient]
        count = 0
        for _, row in subset.sample(n=min(50, len(subset)), random_state=42).iterrows():
            sname = padded_sample_name(row["path"])
            if (PADDED_DATA / sname).exists():
                samples.append((orient, sname, row["path"]))
                count += 1
                if count >= 2:
                    break

    n = len(samples)
    print(f"\nSelected {n} samples across {len(orientations)} orientations")

    # Gallery: 6 columns per row
    # input | SAM mask | mesh overlay | MLP render | pixel (same) | pixel (3/4)
    fig, axes = plt.subplots(n, 6, figsize=(24, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle("v5: Vanilla MagicPony + Orientation Supervision (50K iters)", fontsize=16, y=1.01)

    for i, (orient, sname, img_path) in enumerate(samples):
        print(f"\n[{i + 1}/{n}] {orient}: {sname}")
        pdir = PADDED_DATA / sname
        padded_img = np.array(Image.open(pdir / "rgb.png").convert("RGB"))
        padded_mask = np.array(Image.open(pdir / "mask.png"))

        result = process_sample(model, glctx, padded_img, padded_mask)
        print(
            f"  {result['n_vis']} visible, {result['n_fg']} fg, "
            f"SAM overlap: {result['overlap_pct']:.0f}%"
        )

        axes[i, 0].imshow(padded_img)
        axes[i, 0].set_title(f"{orient}\n{sname[:25]}", fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(padded_mask, cmap="gray")
        axes[i, 1].set_title("SAM mask", fontsize=9)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(result["overlay"])
        axes[i, 2].set_title(
            f"Mesh overlay\n({result['overlap_pct']:.0f}% SAM overlap)", fontsize=9
        )
        axes[i, 2].axis("off")

        axes[i, 3].imshow(result["mlp_render"])
        axes[i, 3].set_title("MLP texture", fontsize=9)
        axes[i, 3].axis("off")

        axes[i, 4].imshow(result["pixel_same"])
        axes[i, 4].set_title("Pixel (same pose)", fontsize=9)
        axes[i, 4].axis("off")

        axes[i, 5].imshow(result["pixel_34"])
        axes[i, 5].set_title("Pixel (3/4 front)", fontsize=9)
        axes[i, 5].axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "v5_gallery.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")

    # Also render canonical mesh from multiple views
    print("\n=== Canonical mesh views ===")
    with torch.no_grad():
        prior_shape, _ = model.netBase(total_iter=50000, is_training=False)

    verts = prior_shape.v_pos[0].cpu().numpy()
    faces = prior_shape.t_pos_idx[0].cpu().numpy()
    print(f"Canonical mesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    views = [
        ("Front", 0, 0),
        ("Left", 0, -90),
        ("Right", 0, 90),
        ("Top", 90, 0),
        ("3/4 Left", 20, -45),
        ("3/4 Right", 20, 45),
    ]

    fig2 = plt.figure(figsize=(18, 11))
    fig2.suptitle("v5: Learned Canonical Shape (50K iters)", fontsize=16)

    for i, (name, elev, azim) in enumerate(views):
        ax = fig2.add_subplot(2, 3, i + 1, projection="3d")
        tri_verts = verts[faces]
        mesh_coll = Poly3DCollection(
            tri_verts, alpha=0.7, edgecolor=(0.2, 0.2, 0.2, 0.1), linewidth=0.1
        )

        v0, v1, v2 = tri_verts[:, 0], tri_verts[:, 1], tri_verts[:, 2]
        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-8, None)
        normals = normals / norms

        light_dir = np.array([0.3, 0.8, 0.5])
        light_dir /= np.linalg.norm(light_dir)
        intensity = np.clip(normals @ light_dir, 0.15, 1.0)

        colors = np.zeros((len(faces), 4))
        colors[:, 0] = 0.65 * intensity
        colors[:, 1] = 0.45 * intensity
        colors[:, 2] = 0.30 * intensity
        colors[:, 3] = 0.9
        mesh_coll.set_facecolor(colors)
        ax.add_collection3d(mesh_coll)

        ax.view_init(elev=elev, azim=azim)
        center = verts.mean(axis=0)
        extent = np.abs(verts - center).max() * 1.2
        ax.set_xlim(center[0] - extent, center[0] + extent)
        ax.set_ylim(center[1] - extent, center[1] + extent)
        ax.set_zlim(center[2] - extent, center[2] + extent)
        ax.set_title(name, fontsize=13)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_aspect("equal")

    plt.tight_layout()
    mesh_path = OUTPUT_DIR / "v5_canonical_mesh.png"
    fig2.savefig(mesh_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {mesh_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
