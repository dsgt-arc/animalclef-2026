#!/usr/bin/env python3
"""Render the canonical mesh from the trained constrained turtle SDF."""

import sys
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))
VENDOR_DIR = os.path.join(REPO_ROOT, "vendor/3DAnimals")
sys.path.insert(0, VENDOR_DIR)

import torch  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

EXP_DIR = os.path.join(REPO_ROOT, "users/anthony/experiments/008-sea-turtle-reid")
CKPT_PATH = os.path.join(EXP_DIR, "artifacts/models/turtle-constrained/checkpoint50000.pth")
OUT_DIR = os.path.join(EXP_DIR, "artifacts/exploration")


def extract_mesh():
    """Extract canonical mesh on CPU using marching cubes (no GPU needed)."""
    os.chdir(VENDOR_DIR)
    sys.path.insert(0, os.path.join(EXP_DIR, "src"))
    from turtle_reid.geometry import PARAM_NAMES

    # Load checkpoint and extract raw_params
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    state = ckpt["netBase"] if "netBase" in ckpt else ckpt.get("model", ckpt)

    raw_params = None
    for key in state:
        if "netShape.raw_params" in key:
            raw_params = state[key].cpu()
            print(f"Loaded raw_params from key: {key}")
            break

    if raw_params is None:
        print("WARNING: raw_params not found, using defaults")
        raw_params = torch.zeros(len(PARAM_NAMES))

    # Print learned parameters
    from turtle_reid.geometry import PARAM_MINS, PARAM_MAXS

    t = torch.sigmoid(raw_params)
    values = PARAM_MINS + t * (PARAM_MAXS - PARAM_MINS)
    print("\nLearned anatomical parameters:")
    for i, name in enumerate(PARAM_NAMES):
        print(f"  {name}: {values[i].item():.4f}")

    # Evaluate SDF on a regular grid and extract isosurface
    from skimage.measure import marching_cubes

    grid_res = 128
    scale = 5.0
    lin = torch.linspace(-scale / 2, scale / 2, grid_res)
    gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

    # Evaluate SDF (positive = inside)
    # Inline the SDF computation to avoid CUDA dependency from DMTet import
    from turtle_reid.geometry import _smooth_clamp

    hl, hw, hh = values[0], values[1], values[2]
    bl, bh_val, bw = values[3], values[4], values[5]
    tb, tf = values[6], values[7]

    head_scale = scale * 0.3
    rx = hw / 2 * head_scale
    ry = hh / 2 * head_scale
    rz = hl / 2 * head_scale

    x, y, z = pts.unbind(-1)
    x = x.abs()  # symmetrize

    dorsal = _smooth_clamp(y / ry, k=8)
    y_warped = y * (1.0 + tf * dorsal * 0.5)

    front = _smooth_clamp(z / rz, k=6)
    vert_mask = torch.exp(-0.5 * (y / (ry * 0.7)) ** 2)
    horiz_mask = torch.exp(-0.5 * (x / (bw / 2 * head_scale)) ** 2)
    snout_mask = front * vert_mask * horiz_mask
    z_warped = z - snout_mask * bl * head_scale

    tip_mask = snout_mask**2
    y_warped = y_warped + tip_mask * bh_val * head_scale

    posterior = _smooth_clamp(-z / rz * 0.5 + 0.3, k=6)
    lateral = _smooth_clamp(x / rx - 0.3, k=6)
    mid_height = torch.exp(-0.5 * ((y - 0.05 * ry) / (ry * 0.5)) ** 2)
    bulge_mask = posterior * lateral * mid_height
    x_warped = x / (1.0 + tb * bulge_mask * 2.0)

    back = _smooth_clamp(-z / rz - 0.3, k=6)
    neck_factor = 1.0 + back * 0.3
    x_warped = x_warped * neck_factor
    y_warped = y_warped * neck_factor

    dist = torch.sqrt((x_warped / rx) ** 2 + (y_warped / ry) ** 2 + (z_warped / rz) ** 2 + 1e-8)
    sdf = (1.0 - dist).numpy().reshape(grid_res, grid_res, grid_res)

    # Marching cubes at isosurface=0
    verts, faces, normals, _ = marching_cubes(sdf, level=0.0)
    # Scale back to world coordinates
    verts = verts / grid_res * scale - scale / 2
    print(f"\nMesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")
    return verts, faces


def render_views(verts, faces, out_path):
    views = [
        ("Front", 0, 0),
        ("Left", 0, -90),
        ("Right", 0, 90),
        ("Top", 90, 0),
        ("3/4 Left", 20, -45),
        ("3/4 Right", 20, 45),
    ]

    fig = plt.figure(figsize=(18, 11))
    fig.suptitle("Constrained Turtle SDF — Learned Canonical Shape (50K iters)", fontsize=16)

    for i, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")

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
        ax.set_xlabel("X (width)")
        ax.set_ylabel("Y (height)")
        ax.set_zlabel("Z (length)")
        ax.set_aspect("equal")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved to {out_path}")


def main():
    verts, faces = extract_mesh()
    render_views(verts, faces, os.path.join(OUT_DIR, "canonical_mesh_constrained_50k.png"))


if __name__ == "__main__":
    main()
