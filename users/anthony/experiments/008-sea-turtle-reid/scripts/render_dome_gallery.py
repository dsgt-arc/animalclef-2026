"""Render dome projection for multiple turtles across orientations.

Shows: input | SAM mask | dome overlay | MLP render | pixel texture (same pose) | pixel texture (3/4 view)
One row per turtle, sampling across orientations.

Usage: sbatch jobs/run-script.sbatch scripts/render_dome_gallery.py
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

import nvdiffrast.torch as dr  # noqa: E402
from model.render import util as render_util  # noqa: E402
from model.render.renderutils import xfm_points  # noqa: E402

OUTPUT_DIR = exp_root / "artifacts/exploration/constrained_renders"
PADDED_DATA = exp_root / "artifacts/magicpony-data-padded/train"
METADATA = Path("~/scratch/animalclef-2026/data/animal-clef-2026/metadata.csv").expanduser()
DATA_DIR = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()

# Find latest dome checkpoint (v2 > v1)
dome_ckpts = sorted(
    glob.glob(str(exp_root / "artifacts/models/turtle-dome-v2/checkpoint*.pth"))
) or sorted(glob.glob(str(exp_root / "artifacts/models/turtle-dome/checkpoint*.pth")))
CKPT_PATH = dome_ckpts[-1] if dome_ckpts else None

UV_SIZE = 512


def load_model():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from turtle_reid.model import build_turtle_model

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(fauna_root / "config"), version_base=None):
        cfg = compose(config_name="train_turtle_constrained")

    # Detect param count from checkpoint to pick geometry version
    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    n_params = None
    for key in ckpt.get("netBase", {}):
        if "netShape.raw_params" in key:
            n_params = ckpt["netBase"][key].shape[0]
            break

    geometry = "dome" if n_params and n_params >= 4 else "ellipsoid"
    print(f"Checkpoint has {n_params} shape params → geometry={geometry}")

    model = build_turtle_model(cfg.model, geometry=geometry)
    model.to("cuda")
    model.set_eval()

    model.load_model_state(ckpt)
    print(f"Loaded: {CKPT_PATH}")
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
            tex,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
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

    if CKPT_PATH is None:
        print("No checkpoint found!")
        return

    print(f"Checkpoint: {CKPT_PATH}")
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

    ckpt_name = Path(CKPT_PATH).stem

    # ---- Gallery: 6 columns per row ----
    # input | SAM mask | dome overlay | MLP render | pixel (same) | pixel (3/4)
    fig, axes = plt.subplots(n, 6, figsize=(24, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(f"Quarter-Dome Projection Gallery ({ckpt_name})", fontsize=16, y=1.01)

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
            f"Dome overlay\n({result['overlap_pct']:.0f}% SAM overlap)", fontsize=9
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
    out_path = OUTPUT_DIR / f"dome_gallery_{ckpt_name}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")
    print("Done!")


if __name__ == "__main__":
    main()
