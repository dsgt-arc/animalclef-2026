"""Manual projection test: project turtle images onto a fixed ellipsoid mesh.

This is the go/no-go gate for the fixed-mesh pipeline. Pick images with
known orientations, set camera pose manually from the label, project pixels
onto the ellipsoid, and render the UV texture. If scute patterns are visible
and recognizable in UV space, the approach is viable.

No training needed. Uses PyTorch3D for rasterization (no nvdiffrast required).

Run via sbatch (needs GPU for rasterization):
    sbatch jobs/run-render.sbatch -- scripts/manual_projection_test.py
Or in salloc with the persistent venv.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

OUTPUT_DIR = Path("artifacts/exploration/manual_projection")
METADATA = Path("~/scratch/animalclef-2026/data/animal-clef-2026/metadata.csv").expanduser()
DATA_ROOT = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()

# Orientation → approximate (azimuth_deg, elevation_deg)
ORIENTATION_POSES = {
    "left": (90, 0),
    "right": (270, 0),
    "topleft": (90, 30),
    "topright": (270, 30),
    "top": (180, 60),
    "front": (180, 0),
    "down": (180, -30),
}

UV_SIZE = 256


def create_half_ellipsoid(rx=1.0, ry=0.8, rz=1.3, n_lat=32, n_lon=64):
    """Create a half-ellipsoid mesh (front hemisphere) with cylindrical UV.

    The front hemisphere covers azimuth [-90°, +90°] — the visible portion
    of a turtle head from the front arc.

    Returns:
        verts: (V, 3) numpy array
        faces: (F, 3) numpy array of int
        uvs: (V, 2) numpy array in [0, 1]
    """
    verts = []
    uvs = []

    for i in range(n_lat + 1):
        lat = math.pi * (i / n_lat - 0.5)  # -pi/2 to pi/2
        for j in range(n_lon + 1):
            lon = math.pi * (j / n_lon - 0.5)  # -pi/2 to pi/2 (front hemisphere)

            x = rx * math.cos(lat) * math.sin(lon)
            y = ry * math.sin(lat)
            z = rz * math.cos(lat) * math.cos(lon)

            verts.append([x, y, z])

            # Cylindrical UV: u from longitude, v from latitude
            u = j / n_lon  # 0 to 1
            v = i / n_lat  # 0 to 1
            uvs.append([u, v])

    verts = np.array(verts, dtype=np.float32)
    uvs = np.array(uvs, dtype=np.float32)

    # Build faces (two triangles per grid cell)
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            v00 = i * (n_lon + 1) + j
            v10 = (i + 1) * (n_lon + 1) + j
            v01 = i * (n_lon + 1) + (j + 1)
            v11 = (i + 1) * (n_lon + 1) + (j + 1)
            faces.append([v00, v10, v01])
            faces.append([v10, v11, v01])

    faces = np.array(faces, dtype=np.int64)

    return verts, faces, uvs


def camera_from_angles(azimuth_deg, elevation_deg, distance=3.0):
    """Create a look-at camera matrix from azimuth and elevation.

    Returns R (3x3) and T (3,) for PyTorch3D convention.
    """
    from pytorch3d.renderer import look_at_view_transform

    R, T = look_at_view_transform(
        dist=distance,
        elev=elevation_deg,
        azim=azimuth_deg,
    )
    return R[0], T[0]  # unbatch


def project_image_to_uv(
    image: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Project an image onto the mesh and produce a UV texture map.

    Args:
        image: (H, W, 3) uint8 RGB
        verts, faces, uvs: mesh data
        azimuth_deg, elevation_deg: camera pose
        device: torch device

    Returns:
        uv_texture: (UV_SIZE, UV_SIZE, 3) float32 [0, 1]
        uv_mask: (UV_SIZE, UV_SIZE) bool — which UV pixels have data
    """
    from pytorch3d.renderer import (
        FoVPerspectiveCameras,
        MeshRasterizer,
        RasterizationSettings,
        TexturesUV,
        look_at_view_transform,
    )
    from pytorch3d.structures import Meshes

    img_h, img_w = image.shape[:2]
    image_t = torch.tensor(image, dtype=torch.float32, device=device) / 255.0

    verts_t = torch.tensor(verts, dtype=torch.float32, device=device).unsqueeze(0)
    faces_t = torch.tensor(faces, dtype=torch.long, device=device).unsqueeze(0)
    uvs_t = torch.tensor(uvs, dtype=torch.float32, device=device).unsqueeze(0)

    # Create a dummy texture (we'll use the rasterizer for UV lookup, not rendering)
    dummy_tex = torch.ones(1, UV_SIZE, UV_SIZE, 3, device=device)
    textures = TexturesUV(maps=dummy_tex, faces_uvs=faces_t, verts_uvs=uvs_t)
    mesh = Meshes(verts=verts_t, faces=faces_t, textures=textures)

    # Camera
    R, T = look_at_view_transform(dist=3.0, elev=elevation_deg, azim=azimuth_deg)
    cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=60)

    # Rasterize at image resolution to get per-pixel fragment info
    raster_settings = RasterizationSettings(
        image_size=(img_h, img_w),
        blur_radius=0.0,
        faces_per_pixel=1,
    )
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(mesh)

    # Get pixel-to-face mapping
    pix_to_face = fragments.pix_to_face[0, :, :, 0]  # (H, W) face indices, -1 for background
    bary_coords = fragments.bary_coords[0, :, :, 0]  # (H, W, 3) barycentric

    # For each visible pixel, compute its UV coordinate
    visible = pix_to_face >= 0  # (H, W) bool
    visible_faces = pix_to_face[visible]  # (N,)
    visible_bary = bary_coords[visible]  # (N, 3)

    # Get UV coordinates of each face's vertices
    face_uvs = uvs_t[0][faces_t[0][visible_faces]]  # (N, 3, 2)

    # Interpolate UV using barycentric coordinates
    pixel_uvs = (visible_bary.unsqueeze(-1) * face_uvs).sum(dim=1)  # (N, 2)

    # Map UV [0,1] → pixel indices in UV texture
    uv_x = (pixel_uvs[:, 0] * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)
    uv_y = ((1 - pixel_uvs[:, 1]) * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)  # flip v

    # Get image colors at visible pixels
    visible_pixels = image_t[visible]  # (N, 3)

    # Scatter image colors to UV space
    uv_texture = torch.zeros(UV_SIZE, UV_SIZE, 3, device=device)
    uv_count = torch.zeros(UV_SIZE, UV_SIZE, 1, device=device)

    # Average colors when multiple pixels map to the same UV location
    uv_texture.index_put_((uv_y, uv_x), visible_pixels, accumulate=True)
    uv_count.index_put_((uv_y, uv_x), torch.ones(len(uv_y), 1, device=device), accumulate=True)
    uv_count = uv_count.clamp(min=1)
    uv_texture = uv_texture / uv_count

    uv_mask = (uv_count.squeeze(-1) > 0).cpu().numpy()
    uv_texture = uv_texture.cpu().numpy()

    return uv_texture, uv_mask


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Create mesh
    verts, faces, uvs = create_half_ellipsoid()
    print(f"Mesh: {len(verts)} vertices, {len(faces)} faces")

    # Load metadata, pick 1-2 large images per orientation
    df = pd.read_csv(METADATA)
    turtles = df[(df["dataset"] == "SeaTurtleID2022") & (df["split"] == "train")]

    # Pick images: for each orientation, find a large, clear image
    test_orientations = ["left", "right", "topleft", "topright", "front"]
    selected = []

    for orient in test_orientations:
        subset = turtles[turtles["orientation"] == orient].copy()
        if len(subset) == 0:
            continue
        # Pick a random large image
        subset = subset.sample(n=min(3, len(subset)), random_state=42)
        for _, row in subset.iterrows():
            img_path = DATA_ROOT / row["path"]
            if img_path.exists():
                img = Image.open(img_path)
                if min(img.size) >= 200:  # only large-ish images
                    selected.append((orient, row["path"], row["identity"]))
                    break

    print(f"\nSelected {len(selected)} images:")
    for orient, path, identity in selected:
        print(f"  {orient:>10s}: {path} ({identity})")

    # Project each image
    n = len(selected)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i, (orient, path, identity) in enumerate(selected):
        img = np.array(Image.open(DATA_ROOT / path).convert("RGB"))
        az, el = ORIENTATION_POSES[orient]

        print(f"\nProjecting {orient} (az={az}°, el={el}°)...")
        uv_texture, uv_mask = project_image_to_uv(img, verts, faces, uvs, az, el, device=device)

        coverage = uv_mask.sum() / uv_mask.size
        print(f"  UV coverage: {coverage:.1%}")

        # Plot: original | UV texture | UV mask | UV texture masked
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"{orient} (az={az}°, el={el}°)")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(uv_texture)
        axes[i, 1].set_title(f"UV texture ({coverage:.0%} coverage)")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(uv_mask, cmap="gray")
        axes[i, 2].set_title("UV visibility mask")
        axes[i, 2].axis("off")

        # Overlay: UV texture with mask applied
        masked = uv_texture.copy()
        masked[~uv_mask] = 0.2  # gray background for unlit areas
        axes[i, 3].imshow(masked)
        axes[i, 3].set_title("UV masked")
        axes[i, 3].axis("off")

    plt.suptitle("Manual Projection Test: Image → Ellipsoid → UV", fontsize=14)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "projection_test.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {output_path}")
    plt.close()

    # Also save individual UV textures for closer inspection
    for i, (orient, path, identity) in enumerate(selected):
        img = np.array(Image.open(DATA_ROOT / path).convert("RGB"))
        az, el = ORIENTATION_POSES[orient]
        uv_texture, uv_mask = project_image_to_uv(img, verts, faces, uvs, az, el, device=device)
        uv_img = Image.fromarray((uv_texture * 255).astype(np.uint8))
        uv_img.save(OUTPUT_DIR / f"uv_{orient}_{Path(path).stem}.png")

    print("Done.")


if __name__ == "__main__":
    main()
