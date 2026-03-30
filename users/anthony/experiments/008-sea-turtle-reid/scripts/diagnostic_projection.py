"""Diagnostic: visualize each step of pixel → mesh → UV projection.

Shows:
1. Input image with mesh silhouette overlay (does the mesh align with the head?)
2. The rasterized depth/face-id map (what the model "sees")
3. Per-pixel 3D position on canonical mesh (what the MLP texture uses)
4. Pixel texture projected back from the same viewpoint (round-trip test)
5. MLP render for comparison

If the mesh silhouette doesn't align with the head in the image,
the pose prediction is off. If it aligns but the re-projected texture
looks wrong, the UV mapping is the problem.

Usage: sbatch jobs/run-script.sbatch scripts/diagnostic_projection.py
"""

from __future__ import annotations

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

CKPT_PATH = exp_root / "artifacts/models/turtle-constrained/checkpoint50000.pth"
OUTPUT_DIR = exp_root / "artifacts/exploration/constrained_renders"
PADDED_DATA = exp_root / "artifacts/magicpony-data-padded/train"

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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading model...")
    model = load_model()

    # Load sample
    padded_dir = PADDED_DATA / SAMPLE_NAME
    padded_img = np.array(Image.open(padded_dir / "rgb.png").convert("RGB"))
    padded_mask = np.array(Image.open(padded_dir / "mask.png"))
    print(f"Sample: {SAMPLE_NAME}")

    # Forward pass
    img_tensor = torch.tensor(padded_img, dtype=torch.float32, device="cuda")
    img_tensor = img_tensor.permute(2, 0, 1) / 255.0
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)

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

    # Print pose info
    pose_np = pose[0].cpu().numpy()
    rot_mat = pose_np[:9].reshape(3, 3)
    trans = pose_np[9:]
    print(f"Rotation matrix:\n{rot_mat}")
    print(f"Translation: {trans}")
    print(f"Camera position: {campos[0].cpu().numpy()}")

    deformed_verts = shape.v_pos[0]  # (V, 3)
    deformed_faces = shape.t_pos_idx[0]  # (F, 3)
    prior_verts = prior_shape.v_pos[0]  # (V, 3) canonical positions

    print(f"Mesh: {deformed_verts.shape[0]} verts, {deformed_faces.shape[0]} faces")
    print(
        f"Vertex range: x=[{deformed_verts[:, 0].min():.3f}, {deformed_verts[:, 0].max():.3f}]"
        f" y=[{deformed_verts[:, 1].min():.3f}, {deformed_verts[:, 1].max():.3f}]"
        f" z=[{deformed_verts[:, 2].min():.3f}, {deformed_verts[:, 2].max():.3f}]"
    )

    # ---- Rasterize ----
    if model.glctx is None:
        model.glctx = dr.RasterizeGLContext()

    v_pos_clip = xfm_points(deformed_verts.unsqueeze(0), mvp, use_python=True)
    rast, _ = dr.rasterize(
        model.glctx, v_pos_clip.float().contiguous(), deformed_faces.int().contiguous(), (256, 256)
    )

    # Face IDs (1-indexed, 0 = background)
    face_ids = rast[0, :, :, 3].long()  # (H, W)
    mesh_mask = (face_ids > 0).cpu().numpy()
    depth = rast[0, :, :, 2].cpu().numpy()

    print(
        f"Mesh covers {mesh_mask.sum()} / {mesh_mask.size} pixels ({mesh_mask.sum() / mesh_mask.size:.1%})"
    )

    # Interpolate 3D positions on canonical mesh at each pixel
    # This is what the MLP texture uses as input
    prior_pos_interp, _ = dr.interpolate(
        prior_verts.unsqueeze(0).float().contiguous(), rast, deformed_faces.int().contiguous()
    )  # (1, H, W, 3) — canonical 3D position at each pixel

    canon_pos = prior_pos_interp[0].cpu().numpy()  # (H, W, 3)

    # ---- Model's own render (MLP texture) ----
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

    # ---- Round-trip test ----
    # For each visible pixel: take its color from the input image,
    # then paint it back at the SAME pixel position.
    # This should exactly reproduce the input image (minus background).
    img_float = padded_img.astype(np.float32) / 255.0
    sam_mask = padded_mask > 127
    roundtrip = np.ones_like(img_float)  # white background
    fg_mask = mesh_mask & sam_mask
    roundtrip[fg_mask] = img_float[fg_mask]

    # ---- Plot ----
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f"Projection Diagnostic — {SAMPLE_NAME}", fontsize=16)

    # Row 1
    # 1. Input image
    axes[0, 0].imshow(padded_img)
    axes[0, 0].set_title("Input image")
    axes[0, 0].axis("off")

    # 2. Image + mesh silhouette overlay
    overlay = padded_img.copy().astype(np.float32) / 255.0
    # Draw mesh contour in red
    from scipy.ndimage import binary_dilation

    contour = binary_dilation(mesh_mask, iterations=1) & ~mesh_mask
    overlay[contour] = [1, 0, 0]
    # Also tint mesh interior slightly
    overlay[mesh_mask] = overlay[mesh_mask] * 0.7 + np.array([0, 0.3, 0]) * 0.3
    axes[0, 1].imshow(overlay)
    axes[0, 1].set_title("Mesh silhouette on image\n(red=edge, green tint=mesh)")
    axes[0, 1].axis("off")

    # 3. SAM mask
    axes[0, 2].imshow(padded_mask, cmap="gray")
    axes[0, 2].set_title("SAM mask")
    axes[0, 2].axis("off")

    # 4. Mesh mask
    axes[0, 3].imshow(mesh_mask, cmap="gray")
    axes[0, 3].set_title(f"Mesh rasterization\n({mesh_mask.sum() / mesh_mask.size:.1%} coverage)")
    axes[0, 3].axis("off")

    # Row 2
    # 5. Canonical 3D position (color-coded x=R, y=G, z=B)
    canon_vis = canon_pos.copy()
    # Normalize each channel to [0, 1]
    for c in range(3):
        ch = canon_vis[:, :, c]
        valid = mesh_mask
        if valid.any():
            cmin, cmax = ch[valid].min(), ch[valid].max()
            if cmax > cmin:
                canon_vis[:, :, c] = (ch - cmin) / (cmax - cmin)
    canon_vis[~mesh_mask] = 1.0  # white background
    axes[1, 0].imshow(canon_vis)
    axes[1, 0].set_title("Canonical 3D position\n(R=x, G=y, B=z)")
    axes[1, 0].axis("off")

    # 6. MLP render
    axes[1, 1].imshow(mlp_render)
    axes[1, 1].set_title("MLP texture render")
    axes[1, 1].axis("off")

    # 7. Round-trip (pixels through mesh mask)
    axes[1, 2].imshow(roundtrip)
    axes[1, 2].set_title("Round-trip: input pixels\nmasked by mesh")
    axes[1, 2].axis("off")

    # 8. Depth map
    depth_vis = depth.copy()
    depth_vis[~mesh_mask] = 0
    axes[1, 3].imshow(depth_vis, cmap="viridis")
    axes[1, 3].set_title("Depth map")
    axes[1, 3].axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "diagnostic_projection.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")

    # ---- Also print overlap stats ----
    sam_area = sam_mask.sum()
    mesh_area = mesh_mask.sum()
    overlap = fg_mask.sum()
    print(f"\nSAM mask area: {sam_area} pixels")
    print(f"Mesh area: {mesh_area} pixels")
    print(
        f"Overlap: {overlap} pixels ({overlap / sam_area:.1%} of SAM, {overlap / mesh_area:.1%} of mesh)"
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
