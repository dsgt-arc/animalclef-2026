"""Manual projection test: project turtle images onto a fixed ellipsoid mesh.

Go/no-go gate for the fixed-mesh pipeline. Projects images at hand-chosen poses
onto a half-ellipsoid, produces UV textures, and re-renders the textured mesh
from novel viewpoints to verify quality.

Run via: sbatch jobs/run-script.sbatch scripts/manual_projection_test.py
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

# Orientation → (azimuth_deg, elevation_deg) in PyTorch3D convention.
# Beak points along +Z. PyTorch3D azim=0 looks along +Z.
#
# "left" = turtle's left side visible = camera is at turtle's right (+X)
# "right" = turtle's right side visible = camera is at turtle's left (-X)
# "front" = camera faces the beak directly = azim=0
#
# PyTorch3D: azim=0 → +Z, azim=90 → +X, azim=270 → -X
ORIENTATION_POSES = {
    "left": (90, 0),  # camera at +X, sees turtle's left side
    "right": (270, 0),  # camera at -X, sees turtle's right side
    "topleft": (90, 30),  # camera at +X, elevated
    "topright": (270, 30),  # camera at -X, elevated
    "top": (0, 75),  # camera above, slightly in front
    "front": (0, 0),  # camera at +Z, looking at beak
    "down": (0, -30),  # camera below
}

UV_SIZE = 512  # higher res UV map
RENDER_SIZE = 256  # for rasterization


def create_ellipsoid(rx=1.0, ry=0.8, rz=1.3, n_lat=64, n_lon=128):
    """Create a full ellipsoid mesh with cylindrical UV.

    The full ellipsoid is needed because side-view cameras (azim=90/270)
    need to see curved surface, not the flat edge of a hemisphere.

    UV parameterization: longitude → u, latitude → v.
    The front (beak, +Z) maps to u=0.5, left side (-X) to u=0, right (+X) to u=1.
    """
    verts = []
    uvs = []

    for i in range(n_lat + 1):
        lat = math.pi * (i / n_lat - 0.5)  # -pi/2 to pi/2
        for j in range(n_lon + 1):
            lon = 2 * math.pi * (j / n_lon)  # 0 to 2*pi (full circle)

            x = rx * math.cos(lat) * math.sin(lon)
            y = ry * math.sin(lat)
            z = rz * math.cos(lat) * math.cos(lon)

            verts.append([x, y, z])

            u = j / n_lon  # 0 to 1 around the equator
            v = i / n_lat  # 0 to 1 bottom to top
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

    faces = np.array(faces, dtype=np.int64)
    return verts, faces, uvs


def project_image_to_uv(
    image: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    device: str = "cuda",
    camera_dist: float = 1.8,
    fov: float = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Project an image onto the mesh and produce a UV texture map.

    Returns:
        uv_texture: (UV_SIZE, UV_SIZE, 3) float32 [0, 1]
        uv_mask: (UV_SIZE, UV_SIZE) bool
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

    dummy_tex = torch.ones(1, UV_SIZE, UV_SIZE, 3, device=device)
    textures = TexturesUV(maps=dummy_tex, faces_uvs=faces_t, verts_uvs=uvs_t)
    mesh = Meshes(verts=verts_t, faces=faces_t, textures=textures)

    R, T = look_at_view_transform(dist=camera_dist, elev=elevation_deg, azim=azimuth_deg)
    cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=fov)

    # Rasterize at image resolution
    raster_settings = RasterizationSettings(
        image_size=(img_h, img_w),
        blur_radius=0.0,
        faces_per_pixel=1,
    )
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(mesh)

    pix_to_face = fragments.pix_to_face[0, :, :, 0]
    bary_coords = fragments.bary_coords[0, :, :, 0]

    visible = pix_to_face >= 0
    visible_faces = pix_to_face[visible]
    visible_bary = bary_coords[visible]

    face_uvs = uvs_t[0][faces_t[0][visible_faces]]
    pixel_uvs = (visible_bary.unsqueeze(-1) * face_uvs).sum(dim=1)

    uv_x = (pixel_uvs[:, 0] * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)
    uv_y = ((1 - pixel_uvs[:, 1]) * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)

    visible_pixels = image_t[visible]

    uv_texture = torch.zeros(UV_SIZE, UV_SIZE, 3, device=device)
    uv_count = torch.zeros(UV_SIZE, UV_SIZE, 1, device=device)

    uv_texture.index_put_((uv_y, uv_x), visible_pixels, accumulate=True)
    uv_count.index_put_((uv_y, uv_x), torch.ones(len(uv_y), 1, device=device), accumulate=True)
    uv_count = uv_count.clamp(min=1)
    uv_texture = uv_texture / uv_count

    uv_mask = (uv_count.squeeze(-1) > 0).cpu().numpy()
    uv_texture = uv_texture.cpu().numpy()

    return uv_texture, uv_mask


def render_textured_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    uv_texture: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    device: str = "cuda",
    image_size: int = 512,
) -> np.ndarray:
    """Render the mesh with a UV texture applied, from a given viewpoint.

    Returns: (image_size, image_size, 3) float32 [0, 1]
    """
    from pytorch3d.renderer import (
        FoVPerspectiveCameras,
        MeshRasterizer,
        MeshRenderer,
        PointLights,
        RasterizationSettings,
        SoftPhongShader,
        TexturesUV,
        look_at_view_transform,
    )
    from pytorch3d.structures import Meshes

    verts_t = torch.tensor(verts, dtype=torch.float32, device=device).unsqueeze(0)
    faces_t = torch.tensor(faces, dtype=torch.long, device=device).unsqueeze(0)
    uvs_t = torch.tensor(uvs, dtype=torch.float32, device=device).unsqueeze(0)

    # UV texture as a texture map — flip vertically for PyTorch3D convention
    tex_map = torch.tensor(uv_texture[::-1].copy(), dtype=torch.float32, device=device).unsqueeze(0)
    textures = TexturesUV(maps=tex_map, faces_uvs=faces_t, verts_uvs=uvs_t)
    mesh = Meshes(verts=verts_t, faces=faces_t, textures=textures)

    R, T = look_at_view_transform(dist=2.5, elev=elevation_deg, azim=azimuth_deg)
    cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=40)
    lights = PointLights(
        device=device,
        location=[[0.0, 2.0, 3.0]],
        ambient_color=[[0.7, 0.7, 0.7]],
        diffuse_color=[[0.3, 0.3, 0.3]],
    )

    raster_settings = RasterizationSettings(
        image_size=image_size, blur_radius=0.0, faces_per_pixel=1
    )
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, cameras=cameras, lights=lights),
    )

    image = renderer(mesh)[0, ..., :3].cpu().numpy()
    return image


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    verts, faces, uvs = create_ellipsoid()
    print(f"Mesh: {len(verts)} vertices, {len(faces)} faces")

    df = pd.read_csv(METADATA)
    turtles = df[(df["dataset"] == "SeaTurtleID2022") & (df["split"] == "train")]

    # Pick one large image per orientation
    test_orientations = ["left", "right", "topleft", "topright", "front"]
    selected = []

    for orient in test_orientations:
        subset = turtles[turtles["orientation"] == orient]
        if len(subset) == 0:
            continue
        # Find images > 300px for clearest results
        for _, row in subset.sample(n=min(20, len(subset)), random_state=42).iterrows():
            img_path = DATA_ROOT / row["path"]
            if img_path.exists():
                img = Image.open(img_path)
                if min(img.size) >= 300:
                    selected.append((orient, row["path"], row["identity"]))
                    break
        else:
            # fallback: take any image > 150px
            for _, row in subset.sample(n=min(20, len(subset)), random_state=99).iterrows():
                img_path = DATA_ROOT / row["path"]
                if img_path.exists():
                    img = Image.open(img_path)
                    if min(img.size) >= 150:
                        selected.append((orient, row["path"], row["identity"]))
                        break

    print(f"\nSelected {len(selected)} images:")
    for orient, path, identity in selected:
        img = Image.open(DATA_ROOT / path)
        print(f"  {orient:>10s}: {path} ({img.size[0]}x{img.size[1]})")

    # Main figure: 5 rows × 6 columns
    # [original | UV texture | UV mask | 3D front | 3D 3/4 | 3D same-side]
    n = len(selected)
    fig, axes = plt.subplots(n, 6, figsize=(24, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i, (orient, path, identity) in enumerate(selected):
        img = np.array(Image.open(DATA_ROOT / path).convert("RGB"))
        az, el = ORIENTATION_POSES[orient]

        print(f"\nProjecting {orient} (az={az}°, el={el}°)...")
        uv_texture, uv_mask = project_image_to_uv(img, verts, faces, uvs, az, el, device=device)

        coverage = uv_mask.sum() / uv_mask.size
        print(f"  UV coverage: {coverage:.1%}")

        # Render textured mesh from 3 viewpoints
        render_front = render_textured_mesh(verts, faces, uvs, uv_texture, 0, 0, device=device)
        render_34 = render_textured_mesh(verts, faces, uvs, uv_texture, 45, 15, device=device)
        render_same = render_textured_mesh(verts, faces, uvs, uv_texture, az, el, device=device)

        # Plot row
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"{orient} (az={az}°, el={el}°)\n{identity}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(uv_texture)
        axes[i, 1].set_title(f"UV texture ({coverage:.0%})")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(uv_mask, cmap="gray")
        axes[i, 2].set_title("UV visibility")
        axes[i, 2].axis("off")

        axes[i, 3].imshow(render_front)
        axes[i, 3].set_title("3D: front")
        axes[i, 3].axis("off")

        axes[i, 4].imshow(render_34)
        axes[i, 4].set_title("3D: 3/4 view")
        axes[i, 4].axis("off")

        axes[i, 5].imshow(render_same)
        axes[i, 5].set_title("3D: same angle")
        axes[i, 5].axis("off")

        # Save individual UV textures
        uv_img = Image.fromarray((uv_texture * 255).astype(np.uint8))
        uv_img.save(OUTPUT_DIR / f"uv_{orient}_{Path(path).stem}.png")

    plt.suptitle(
        "Manual Projection Test: Image → Half-Ellipsoid → UV → 3D Re-render",
        fontsize=14,
    )
    plt.tight_layout()

    output_path = OUTPUT_DIR / "projection_test.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {output_path}")
    plt.close()

    # Bonus: find two images of the SAME identity from different angles
    # to test UV consistency
    print("\n=== UV Consistency Test ===")
    multi_view_ids = turtles.groupby("identity").filter(lambda x: len(x) >= 5)
    if len(multi_view_ids) > 0:
        # Find an identity with both "left" and "topleft" views
        for identity in multi_view_ids["identity"].unique()[:20]:
            id_imgs = turtles[turtles["identity"] == identity]
            left = id_imgs[id_imgs["orientation"] == "left"]
            topleft = id_imgs[id_imgs["orientation"] == "topleft"]
            if len(left) > 0 and len(topleft) > 0:
                path_a = left.iloc[0]["path"]
                path_b = topleft.iloc[0]["path"]
                img_a = np.array(Image.open(DATA_ROOT / path_a).convert("RGB"))
                img_b = np.array(Image.open(DATA_ROOT / path_b).convert("RGB"))

                uv_a, mask_a = project_image_to_uv(img_a, verts, faces, uvs, 90, 0, device=device)
                uv_b, mask_b = project_image_to_uv(img_b, verts, faces, uvs, 90, 30, device=device)

                fig2, axes2 = plt.subplots(2, 3, figsize=(12, 8))
                axes2[0, 0].imshow(img_a)
                axes2[0, 0].set_title(f"left view\n{identity}")
                axes2[0, 0].axis("off")
                axes2[0, 1].imshow(uv_a)
                axes2[0, 1].set_title("UV (left)")
                axes2[0, 1].axis("off")
                axes2[0, 2].imshow(
                    render_textured_mesh(verts, faces, uvs, uv_a, 45, 15, device=device)
                )
                axes2[0, 2].set_title("3D re-render (left)")
                axes2[0, 2].axis("off")

                axes2[1, 0].imshow(img_b)
                axes2[1, 0].set_title(f"topleft view\n{identity}")
                axes2[1, 0].axis("off")
                axes2[1, 1].imshow(uv_b)
                axes2[1, 1].set_title("UV (topleft)")
                axes2[1, 1].axis("off")
                axes2[1, 2].imshow(
                    render_textured_mesh(verts, faces, uvs, uv_b, 135, 15, device=device)
                )
                axes2[1, 2].set_title("3D re-render (topleft)")
                axes2[1, 2].axis("off")

                plt.suptitle(
                    f"UV Consistency: Same turtle ({identity}), different views",
                    fontsize=14,
                )
                plt.tight_layout()
                consistency_path = OUTPUT_DIR / "consistency_test.png"
                plt.savefig(consistency_path, dpi=150, bbox_inches="tight")
                print(f"Saved consistency test: {consistency_path}")
                plt.close()
                break

    print("Done.")


if __name__ == "__main__":
    main()
