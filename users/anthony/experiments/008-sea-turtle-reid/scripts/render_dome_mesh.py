#!/usr/bin/env python3
"""Render the quarter-dome canonical mesh from a training checkpoint.

CPU-only (marching cubes), no GPU needed.
Usage: sbatch jobs/render-mesh.sbatch  (after editing CKPT_PATH below)
   or: sbatch jobs/run-script.sbatch scripts/render_dome_mesh.py
"""

import sys
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))
VENDOR_DIR = os.path.join(REPO_ROOT, "vendor/3DAnimals")
sys.path.insert(0, VENDOR_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "users/anthony/experiments/008-sea-turtle-reid/src"))

import torch  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

EXP_DIR = os.path.join(REPO_ROOT, "users/anthony/experiments/008-sea-turtle-reid")
OUT_DIR = os.path.join(EXP_DIR, "artifacts/exploration")

# Use latest available checkpoint
import glob  # noqa: E402

dome_ckpts = sorted(
    glob.glob(os.path.join(EXP_DIR, "artifacts/models/turtle-dome-v2/checkpoint*.pth"))
) or sorted(glob.glob(os.path.join(EXP_DIR, "artifacts/models/turtle-dome/checkpoint*.pth")))
CKPT_PATH = dome_ckpts[-1] if dome_ckpts else None


def evaluate_dome_sdf(raw_params):
    """Evaluate quarter-dome SDF on a grid using learned params. Pure CPU."""
    from turtle_reid.geometry import (
        DOME_PARAM_MINS,
        DOME_PARAM_MAXS,
        DOME_PARAM_NAMES,
        _smooth_clamp,
    )

    t = torch.sigmoid(raw_params)
    values = DOME_PARAM_MINS + t * (DOME_PARAM_MAXS - DOME_PARAM_MINS)

    print("\nLearned dome parameters:")
    for i, name in enumerate(DOME_PARAM_NAMES):
        print(f"  {name}: {values[i].item():.4f}")

    radius = values[0]
    snout = values[1]
    hook = values[2]
    aspect = values[3]
    flatness = values[4] if len(values) > 4 else torch.tensor(1.0)

    scale = 5.0
    head_scale = scale * 0.3

    rx = radius * aspect * head_scale
    ry = radius * flatness * head_scale
    rz = radius * head_scale

    grid_res = 128
    lin = torch.linspace(-scale / 2, scale / 2, grid_res)
    gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

    x, y, z = pts.unbind(-1)
    x = x.abs()  # symmetrize

    # Snout extrusion
    front = _smooth_clamp(z / rz, k=6)
    vert_mask = torch.exp(-0.5 * (y / (ry * 0.6)) ** 2)
    horiz_mask = torch.exp(-0.5 * (x / (rx * 0.5)) ** 2)
    snout_mask = front * vert_mask * horiz_mask
    z_w = z - snout_mask * snout * head_scale

    # Beak hook
    tip_mask = snout_mask**2
    y_w = y + tip_mask * hook * head_scale

    # Posterior taper
    back = _smooth_clamp(-z / rz - 0.3, k=6)
    neck_factor = 1.0 + back * 0.3
    x_w = x * neck_factor
    y_w = y_w * neck_factor

    # Base sphere
    dist = torch.sqrt((x_w / rx) ** 2 + (y_w / ry) ** 2 + (z_w / rz) ** 2 + 1e-8)
    sdf_sphere = 1.0 - dist

    # Floor cut
    y_cut = -0.25 * ry
    sdf_floor = (y - y_cut) / (0.3 * ry)

    # Back cut
    z_cut = -0.4 * rz
    sdf_back = (z - z_cut) / (0.4 * rz)

    # Intersection
    sdf = torch.min(sdf_sphere, torch.min(sdf_floor, sdf_back))
    sdf = sdf.numpy().reshape(grid_res, grid_res, grid_res)

    verts, faces, normals, _ = marching_cubes(sdf, level=0.0)
    verts = verts / grid_res * scale - scale / 2

    print(f"\nMesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")
    return verts, faces


def render_views(verts, faces, out_path, title_suffix=""):
    views = [
        ("Front", 0, 0),
        ("Left", 0, -90),
        ("Right", 0, 90),
        ("Top", 90, 0),
        ("3/4 Left", 20, -45),
        ("3/4 Right", 20, 45),
    ]

    fig = plt.figure(figsize=(18, 11))
    ckpt_name = os.path.basename(CKPT_PATH).replace(".pth", "")
    fig.suptitle(
        f"Quarter-Dome SDF — Learned Shape ({ckpt_name}){title_suffix}",
        fontsize=16,
    )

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
        colors[:, 0] = 0.55 * intensity
        colors[:, 1] = 0.70 * intensity
        colors[:, 2] = 0.55 * intensity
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
    if CKPT_PATH is None:
        print("No dome checkpoint found!")
        return

    print(f"Loading checkpoint: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    state = ckpt.get("netBase", ckpt)

    raw_params = None
    for key in state:
        if "netShape.raw_params" in key:
            raw_params = state[key].cpu()
            print(f"Loaded raw_params from key: {key}")
            break

    if raw_params is None:
        print("WARNING: raw_params not found, using defaults")
        raw_params = torch.zeros(4)

    verts, faces = evaluate_dome_sdf(raw_params)

    ckpt_name = os.path.basename(CKPT_PATH).replace(".pth", "")
    render_views(verts, faces, os.path.join(OUT_DIR, f"dome_mesh_{ckpt_name}.png"))


if __name__ == "__main__":
    main()
