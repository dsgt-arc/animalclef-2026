"""Render the canonical (prior) shape from a MagicPony checkpoint.

Extracts the base shape network's learned mesh and renders it from
multiple viewpoints. This is the "average turtle head" the model has learned.

Usage (needs GPU for nvdiffrast):
    python scripts/render_canonical_mesh.py --checkpoint artifacts/models/magicpony-smoke/checkpoint1000.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description="Render canonical mesh from MagicPony checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pth checkpoint")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/exploration"), help="Output dir"
    )
    parser.add_argument("--config-name", type=str, default="train_magicpony_seaturtle")
    args = parser.parse_args()

    # Resolve paths before chdir
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    # Setup paths
    repo_root = Path(__file__).parents[5]
    fauna_root = repo_root / "vendor" / "3DAnimals"
    sys.path.insert(0, str(fauna_root))

    import os

    old_cwd = os.getcwd()
    os.chdir(fauna_root)

    # Load config via Hydra
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(fauna_root / "config"), version_base=None):
        cfg = compose(config_name=args.config_name)

    # Build model
    from model import build_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg.model)
    model.to(device)

    # Load checkpoint
    cp = torch.load(str(args.checkpoint), map_location=device, weights_only=False)
    model.load_model_state(cp)
    model.set_eval()

    os.chdir(old_cwd)

    # Extract prior (canonical) shape — pass total_iter so DMTet uses correct resolution
    total_iter = cp.get("total_iter", 50000)  # default to high iter for fine grid
    with torch.no_grad():
        prior_shape, _ = model.netBase(total_iter=total_iter, is_training=False)

    # v_pos is (B, V, 3), t_pos_idx is (1, F, 3) — squeeze batch dim
    verts = prior_shape.v_pos[0].detach().cpu().numpy()
    faces = prior_shape.t_pos_idx[0].detach().cpu().numpy()

    print(f"Canonical mesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")
    print(
        f"  Bounds: x=[{verts[:, 0].min():.2f}, {verts[:, 0].max():.2f}]"
        f" y=[{verts[:, 1].min():.2f}, {verts[:, 1].max():.2f}]"
        f" z=[{verts[:, 2].min():.2f}, {verts[:, 2].max():.2f}]"
    )

    # Save as OBJ for external viewing
    obj_path = args.output / f"canonical_mesh_iter{total_iter}.obj"
    with open(obj_path, "w") as f:
        for i in range(verts.shape[0]):
            f.write(f"v {verts[i, 0]:.6f} {verts[i, 1]:.6f} {verts[i, 2]:.6f}\n")
        for i in range(faces.shape[0]):
            f.write(f"f {faces[i, 0] + 1} {faces[i, 1] + 1} {faces[i, 2] + 1}\n")
    print(f"Saved OBJ: {obj_path}")

    # Render from multiple viewpoints using PyTorch3D
    try:
        import matplotlib.pyplot as plt
        from pytorch3d.renderer import (
            FoVPerspectiveCameras,
            MeshRasterizer,
            MeshRenderer,
            PointLights,
            RasterizationSettings,
            SoftPhongShader,
            TexturesVertex,
            look_at_view_transform,
        )
        from pytorch3d.structures import Meshes

        verts_t = torch.tensor(verts, dtype=torch.float32, device=device).unsqueeze(0)
        faces_t = torch.tensor(faces.astype(np.int64), device=device).unsqueeze(0)

        # Uniform gray color
        textures = TexturesVertex(verts_features=torch.ones_like(verts_t) * 0.6)
        mesh = Meshes(verts=verts_t, faces=faces_t, textures=textures)

        raster_settings = RasterizationSettings(image_size=512, blur_radius=0.0, faces_per_pixel=1)
        lights = PointLights(device=device, location=[[0.0, 2.0, 5.0]])

        azimuths = [0, 45, 90, 180, 270]
        titles = ["Front", "3/4 View", "Side", "Back", "Other Side"]
        renders = []

        for az in azimuths:
            R, T = look_at_view_transform(dist=8.0, elev=15.0, azim=az)
            cameras = FoVPerspectiveCameras(device=device, R=R, T=T)
            renderer = MeshRenderer(
                rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
                shader=SoftPhongShader(device=device, cameras=cameras, lights=lights),
            )
            image = renderer(mesh)[0, ..., :3].cpu().numpy()
            renders.append(image)

        fig, axes = plt.subplots(1, len(azimuths), figsize=(4 * len(azimuths), 4))
        for ax, img, title in zip(axes, renders, titles):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")

        plt.suptitle(f"Canonical Turtle Head Mesh (iter {total_iter})")
        plt.tight_layout()

        render_path = args.output / f"canonical_mesh_iter{total_iter}.png"
        plt.savefig(render_path, dpi=150, bbox_inches="tight")
        print(f"Saved render: {render_path}")
        plt.close()

    except Exception as e:
        print(f"PyTorch3D rendering failed: {e}")
        import traceback

        traceback.print_exc()
        print("OBJ file saved — view in MeshLab or similar")


if __name__ == "__main__":
    main()
