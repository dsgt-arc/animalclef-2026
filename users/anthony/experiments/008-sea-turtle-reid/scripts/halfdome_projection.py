"""Half-dome projection: use trained pose estimator + fixed hemisphere mesh.

No retraining needed — reuse the pose predictor from the constrained SDF model,
but project pixels onto a fixed half-dome (nose-cone shape) with hemispherical UV.

Usage: sbatch jobs/run-script.sbatch scripts/halfdome_projection.py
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
METADATA = Path("~/scratch/animalclef-2026/data/animal-clef-2026/metadata.csv").expanduser()
DATA_DIR = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()

UV_SIZE = 512


def create_halfdome_mesh(n_lat=48, n_lon=96, rx=1.0, ry=0.9, rz=1.2, snout_extend=0.3):
    """Create a dome mesh covering the visible portion of a turtle head.

    The dome covers:
    - Latitude: -30° to 90° — extends below equator for side views
    - Longitude: full 360° — camera can see from any side
    - Snout extension along +Z

    The latitude range is key: side-view photos (54% of data) show geometry
    below the equator. Extending to -30° captures most of the visible head
    without wrapping all the way to the throat.

    UV mapping: top-down orthographic projection.
    - u = 0.5 + x / (2*rx)  (left-right)
    - v = 0.5 - z / (2*rz)  (front at top of UV, back at bottom)

    Returns verts (V,3), faces (F,3), uvs (V,2) as numpy arrays.
    """
    lat_min = math.radians(-30)  # extend below equator for side views
    lat_max = math.radians(90)  # top

    verts = []
    uvs = []

    for i in range(n_lat + 1):
        lat = lat_min + (lat_max - lat_min) * (i / n_lat)

        for j in range(n_lon + 1):
            # Full longitude: 0 to 2*pi
            lon = 2 * math.pi * (j / n_lon)

            x = rx * math.cos(lat) * math.sin(lon)
            y = ry * math.sin(lat)
            z = rz * math.cos(lat) * math.cos(lon)

            # Snout extension: push front vertices (+Z) forward
            front_weight = max(0, math.cos(lon)) ** 2
            equator_weight = math.cos(lat) ** 2
            z += snout_extend * front_weight * equator_weight

            verts.append([x, y, z])

            # Top-down UV: orthographic projection from above
            u = 0.5 + x / (2.2 * rx)
            v = 0.5 - z / (2.2 * (rz + snout_extend))
            uvs.append([u, v])

    verts = np.array(verts, dtype=np.float32)
    uvs = np.array(uvs, dtype=np.float32)

    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            v00 = i * (n_lon + 1) + j
            v10 = (i + 1) * (n_lon + 1) + j
            v01 = i * (n_lon + 1) + (j + 1)
            v11 = (i + 1) * (n_lon + 1) + (j + 1)
            faces.append([v00, v10, v01])
            faces.append([v10, v11, v01])

    faces = np.array(faces, dtype=np.int32)
    return verts, faces, uvs


def load_pose_model():
    """Load trained model (we only use the pose predictor)."""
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


def predict_pose(model, padded_img):
    """Get predicted camera matrices from the trained model."""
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
    return mvp, w2c, campos


def project_onto_halfdome(glctx, dome_verts, dome_faces, dome_uvs, mvp, padded_img, padded_mask):
    """Project image pixels onto the half-dome mesh using predicted pose.

    Returns UV texture and mask.
    """
    verts_t = torch.tensor(dome_verts, dtype=torch.float32, device="cuda").unsqueeze(0)
    faces_t = torch.tensor(dome_faces, dtype=torch.int32, device="cuda")
    uvs_t = torch.tensor(dome_uvs, dtype=torch.float32, device="cuda")

    # Transform to clip space using model's predicted MVP
    v_pos_clip = xfm_points(verts_t, mvp, use_python=True)

    # Rasterize
    rast, _ = dr.rasterize(glctx, v_pos_clip.float().contiguous(), faces_t.contiguous(), (256, 256))

    visible = rast[0, :, :, 3].long() - 1 >= 0

    # Interpolate UV at each pixel
    interp_uvs, _ = dr.interpolate(
        uvs_t.unsqueeze(0).float().contiguous(), rast, faces_t.contiguous()
    )
    interp_uvs = interp_uvs[0]  # (H, W, 2)

    # Interpolate 3D position for depth visualization
    interp_pos, _ = dr.interpolate(verts_t.float().contiguous(), rast, faces_t.contiguous())
    world_pos = interp_pos[0]  # (H, W, 3)

    # Project foreground pixels to UV
    img_float = torch.tensor(padded_img, dtype=torch.float32, device="cuda") / 255.0
    mask_bool = torch.tensor(padded_mask > 127, device="cuda")
    fg_visible = visible & mask_bool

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

    n_vis = visible.sum().item()
    n_fg = fg_visible.sum().item()

    return {
        "uv_texture": uv_texture.cpu().numpy(),
        "uv_mask": uv_mask.cpu().numpy(),
        "mesh_mask": visible.cpu().numpy(),
        "world_pos": world_pos.cpu().numpy(),
        "n_visible": n_vis,
        "n_fg": n_fg,
    }


def render_uv_textured_dome(glctx, dome_verts, dome_faces, dome_uvs, mvp, uv_texture_t):
    """Re-render the dome with pixel UV texture from a given viewpoint."""
    verts_t = torch.tensor(dome_verts, dtype=torch.float32, device="cuda").unsqueeze(0)
    faces_t = torch.tensor(dome_faces, dtype=torch.int32, device="cuda")
    uvs_t = torch.tensor(dome_uvs, dtype=torch.float32, device="cuda")

    v_pos_clip = xfm_points(verts_t, mvp, use_python=True)
    rast, _ = dr.rasterize(glctx, v_pos_clip.float().contiguous(), faces_t.contiguous(), (256, 256))

    interp_uvs, _ = dr.interpolate(
        uvs_t.unsqueeze(0).float().contiguous(), rast, faces_t.contiguous()
    )

    # Sample UV texture
    tex = uv_texture_t.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    grid = interp_uvs.clone()
    grid[..., 0] = grid[..., 0] * 2 - 1
    grid[..., 1] = -(grid[..., 1] * 2 - 1)

    sampled = torch.nn.functional.grid_sample(
        tex, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )

    mask = (rast[..., 3:] > 0).float().permute(0, 3, 1, 2)
    result = sampled * mask + (1 - mask)  # white background
    return result[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def make_camera(azim_deg, elev_deg, model):
    """Create MVP matrix for a fixed viewpoint."""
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
    print("Loading model...")
    model = load_pose_model()

    # Create half-dome mesh — radii match the trained ellipsoid's bounding box
    # Original mesh: x=[-0.95, 0.95], y=[-0.87, 0.93], z=[-1.13, 1.49]
    dome_verts, dome_faces, dome_uvs = create_halfdome_mesh(
        n_lat=48, n_lon=96, rx=0.95, ry=0.93, rz=1.1, snout_extend=0.3
    )
    print(f"Half-dome: {len(dome_verts)} verts, {len(dome_faces)} faces")

    glctx = dr.RasterizeGLContext()

    # ---- Test with a single turtle (t002 left view) ----
    sample_name = "t002_AyPUCFEHdl_24"
    padded_dir = PADDED_DATA / sample_name
    padded_img = np.array(Image.open(padded_dir / "rgb.png").convert("RGB"))
    padded_mask = np.array(Image.open(padded_dir / "mask.png"))
    print(f"\nSample: {sample_name}")

    # Get predicted pose
    mvp, w2c, campos = predict_pose(model, padded_img)
    print(f"Camera position: {campos[0].cpu().numpy()}")

    # Project pixels onto half-dome
    result = project_onto_halfdome(
        glctx, dome_verts, dome_faces, dome_uvs, mvp, padded_img, padded_mask
    )
    print(f"Dome: {result['n_visible']} visible, {result['n_fg']} fg pixels")

    # ---- Diagnostic plot ----
    from scipy.ndimage import binary_dilation

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f"Half-Dome Projection Diagnostic — {sample_name}", fontsize=16)

    # Row 1: Input | Dome overlay | SAM mask | Dome mask
    axes[0, 0].imshow(padded_img)
    axes[0, 0].set_title("Input image")
    axes[0, 0].axis("off")

    overlay = padded_img.copy().astype(np.float32) / 255.0
    contour = binary_dilation(result["mesh_mask"], iterations=1) & ~result["mesh_mask"]
    overlay[contour] = [1, 0, 0]
    overlay[result["mesh_mask"]] = overlay[result["mesh_mask"]] * 0.7 + np.array([0, 0.3, 0]) * 0.3
    axes[0, 1].imshow(overlay)
    axes[0, 1].set_title("Dome silhouette on image")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(padded_mask, cmap="gray")
    axes[0, 2].set_title("SAM mask")
    axes[0, 2].axis("off")

    axes[0, 3].imshow(result["mesh_mask"], cmap="gray")
    coverage = result["mesh_mask"].sum() / result["mesh_mask"].size
    axes[0, 3].set_title(f"Dome rasterization ({coverage:.1%})")
    axes[0, 3].axis("off")

    # Row 2: World-space depth | UV texture | UV mask | Round-trip
    # Depth: use Z coordinate of world position
    wp = result["world_pos"]
    depth = wp[:, :, 2].copy()  # Z = depth
    depth[~result["mesh_mask"]] = np.nan
    im = axes[1, 0].imshow(depth, cmap="viridis")
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046)
    axes[1, 0].set_title("World-space Z (depth)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(result["uv_texture"])
    uv_cov = result["uv_mask"].sum() / result["uv_mask"].size
    axes[1, 1].set_title(f"UV texture ({uv_cov:.1%} coverage)")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(result["uv_mask"], cmap="gray")
    axes[1, 2].set_title("UV coverage mask")
    axes[1, 2].axis("off")

    # Round-trip: mask input by dome
    roundtrip = np.ones_like(padded_img, dtype=np.float32)
    fg = result["mesh_mask"] & (padded_mask > 127)
    roundtrip[fg] = padded_img[fg].astype(np.float32) / 255.0
    axes[1, 3].imshow(roundtrip)
    axes[1, 3].set_title("Round-trip (input × dome mask)")
    axes[1, 3].axis("off")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "halfdome_diagnostic.png", dpi=150, bbox_inches="tight")
    print("Saved diagnostic")

    # ---- Multi-view re-renders with pixel texture ----
    uv_texture_t = torch.tensor(result["uv_texture"], dtype=torch.float32, device="cuda")

    novel_views = [
        ("Same pose", None),
        ("Front", (0, 0)),
        ("Left", (90, 0)),
        ("Right", (-90, 0)),
        ("3/4 Left", (45, 15)),
        ("3/4 Right", (-45, 15)),
        ("Top", (0, 60)),
        ("Back", (180, 0)),
    ]

    fig2, axes2 = plt.subplots(2, 4, figsize=(20, 10))
    fig2.suptitle(f"Half-Dome: Pixel Texture Multi-View — {sample_name}", fontsize=16)

    for i, (name, angles) in enumerate(novel_views):
        if angles is None:
            view_mvp = mvp
        else:
            view_mvp = make_camera(angles[0], angles[1], model)

        img = render_uv_textured_dome(
            glctx, dome_verts, dome_faces, dome_uvs, view_mvp, uv_texture_t
        )
        ax = axes2[i // 4, i % 4]
        ax.imshow(img)
        ax.set_title(name)
        ax.axis("off")
        print(f"  {name}: done")

    plt.tight_layout()
    fig2.savefig(OUTPUT_DIR / "halfdome_multiview.png", dpi=150, bbox_inches="tight")
    print("Saved multiview")

    # ---- Same identity comparison ----
    import pandas as pd

    df = pd.read_csv(METADATA)
    turtles = df[(df["dataset"] == "SeaTurtleID2022") & (df["split"] == "train")]

    # Find a turtle with left + right views
    multi_view = turtles.groupby("identity").filter(lambda x: len(x) >= 5)
    for identity in multi_view["identity"].unique()[:30]:
        id_imgs = turtles[turtles["identity"] == identity]
        left = id_imgs[id_imgs["orientation"] == "left"]
        right = id_imgs[id_imgs["orientation"] == "right"]
        if len(left) > 0 and len(right) > 0:
            left_sname = (
                f"{Path(left.iloc[0]['path']).parent.name}_{Path(left.iloc[0]['path']).stem}"
            )
            right_sname = (
                f"{Path(right.iloc[0]['path']).parent.name}_{Path(right.iloc[0]['path']).stem}"
            )
            if (PADDED_DATA / left_sname).exists() and (PADDED_DATA / right_sname).exists():
                print(f"\n=== Same identity: {identity} ===")

                fig3, axes3 = plt.subplots(2, 4, figsize=(20, 10))
                fig3.suptitle(f"Half-Dome: Same Turtle ({identity}) — Left vs Right", fontsize=16)

                for row, (sname, orient) in enumerate(
                    [(left_sname, "left"), (right_sname, "right")]
                ):
                    pdir = PADDED_DATA / sname
                    pimg = np.array(Image.open(pdir / "rgb.png").convert("RGB"))
                    pmask = np.array(Image.open(pdir / "mask.png"))

                    p_mvp, _, p_campos = predict_pose(model, pimg)
                    print(f"  {orient}: camera={p_campos[0].cpu().numpy()}")

                    res = project_onto_halfdome(
                        glctx, dome_verts, dome_faces, dome_uvs, p_mvp, pimg, pmask
                    )
                    print(
                        f"  {orient}: {res['n_fg']} fg pixels, UV coverage={res['uv_mask'].sum() / res['uv_mask'].size:.1%}"
                    )

                    axes3[row, 0].imshow(pimg)
                    axes3[row, 0].set_title(f"{orient} view")
                    axes3[row, 0].axis("off")

                    axes3[row, 1].imshow(res["uv_texture"])
                    axes3[row, 1].set_title("UV texture")
                    axes3[row, 1].axis("off")

                    axes3[row, 2].imshow(res["uv_mask"], cmap="gray")
                    axes3[row, 2].set_title("UV coverage")
                    axes3[row, 2].axis("off")

                    # Re-render from 3/4 view
                    uv_t = torch.tensor(res["uv_texture"], dtype=torch.float32, device="cuda")
                    rerender = render_uv_textured_dome(
                        glctx, dome_verts, dome_faces, dome_uvs, make_camera(45, 15, model), uv_t
                    )
                    axes3[row, 3].imshow(rerender)
                    axes3[row, 3].set_title("Re-render (3/4 view)")
                    axes3[row, 3].axis("off")

                plt.tight_layout()
                fig3.savefig(
                    OUTPUT_DIR / "halfdome_same_identity.png", dpi=150, bbox_inches="tight"
                )
                print("Saved same-identity comparison")
                break

    print("\nDone!")


if __name__ == "__main__":
    main()
