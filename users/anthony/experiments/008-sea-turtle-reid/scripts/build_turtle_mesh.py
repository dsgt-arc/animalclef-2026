"""Build and visualize an anatomically-proportioned loggerhead turtle head mesh.

Based on morphometric data from Bolten 1999, Wyneken 2001:
- HW/HL ≈ 0.82 (head is 82% as wide as long)
- HH/HL ≈ 0.62 (head is 62% as tall as long)
- Beak is ~30% of head length, hooked downward
- Eyes at ~45% from snout, ~45% of head width apart
- Crown is flattened dorsally

Run via: sbatch jobs/run-script.sbatch scripts/build_turtle_mesh.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

OUTPUT_DIR = Path("artifacts/exploration/turtle_mesh")


def create_turtle_head(
    # Global dimensions (ratios of head_length)
    head_length: float = 1.0,
    head_width: float = 0.82,
    head_height: float = 0.62,
    # Beak
    beak_length: float = 0.18,
    beak_hook: float = 0.04,
    beak_width: float = 0.50,
    # Features
    interorbital_width: float = 0.37,
    temporal_bulge: float = 0.05,
    top_flatness: float = 0.20,
    # Resolution
    n_rings: int = 48,
    n_segments: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a loggerhead turtle head mesh from anatomical parameters.

    Coordinate system:
    - X: left-right (turtle's left is +X)
    - Y: up-down (dorsal is +Y)
    - Z: front-back (beak points toward +Z)

    Construction:
    1. Start with a unit sphere
    2. Scale to anatomical proportions (ellipsoid)
    3. Flatten the crown (top_flatness)
    4. Extrude beak (front vertices push +Z, taper, hook downward)
    5. Add temporal bulge (widen at cheek region)
    6. UV unwrap with beak/prefrontals centered

    Returns:
        verts: (V, 3) float32
        faces: (F, 3) int64
        uvs: (V, 2) float32 in [0, 1]
    """
    verts = []
    uvs = []

    for i in range(n_rings + 1):
        t_lat = i / n_rings  # 0 (bottom) to 1 (top)
        lat = math.pi * (t_lat - 0.5)  # -pi/2 to pi/2

        for j in range(n_segments + 1):
            t_lon = j / n_segments  # 0 to 1
            lon = 2 * math.pi * (t_lon - 0.5)  # -pi to pi

            # Unit sphere
            cos_lat = math.cos(lat)
            sin_lat = math.sin(lat)
            cos_lon = math.cos(lon)
            sin_lon = math.sin(lon)

            sx = cos_lat * sin_lon  # -1 to 1 (left-right)
            sy = sin_lat  # -1 to 1 (bottom-top)
            sz = cos_lat * cos_lon  # -1 to 1 (back-front)

            # --- 1. Anatomical ellipsoid scaling ---
            x = sx * (head_width / 2)
            y = sy * (head_height / 2)
            z = sz * (head_length / 2)

            # --- 2. Crown flattening ---
            # Compress dorsal region (y > 0) more at the top
            if sy > 0:
                flatten = 1.0 - top_flatness * sy**2
                y *= flatten

            # --- 3. Temporal bulge ---
            # Widen the posterior-lateral region (cheeks behind eyes)
            # Active when: facing sideways (|sx| > 0.3) AND posterior (sz < 0.3)
            lateral = abs(sx)
            posterior = max(0, 0.3 - sz) / 1.3  # 0 at front, ~1 at back
            # Only at mid-height (near eye level)
            mid_height = max(0, 1.0 - (sy - 0.1) ** 2 / 0.25)
            bulge = lateral * posterior * mid_height * temporal_bulge
            x += math.copysign(bulge, sx)

            # --- 4. Snout/beak extrusion ---
            # Loggerhead snout is BROAD and BLUNT, not pointed.
            # It's a wide, rounded protrusion, not a tapered beak.
            front = max(0, sz) / (head_length / 2)  # 0–1

            # Broad vertical region participates (most of the front face)
            vert_factor = max(0, 1.0 - abs(sy) / 0.7)
            # Wide horizontal region (snout is nearly as wide as the head)
            horiz_factor = max(0, 1.0 - abs(sx) / (beak_width / 2))

            # Smooth blend — use cubic for gradual falloff
            snout_factor = front**1.5 * vert_factor * horiz_factor
            snout_factor = max(0, min(1, snout_factor))

            if snout_factor > 0.01:
                # Push forward — moderate extrusion
                z += snout_factor * beak_length

                # Gentle taper: only narrow slightly at the very tip
                taper = 1.0 - snout_factor**2 * 0.25
                x *= taper

                # Slight vertical compression at snout (flatter cross-section)
                y *= 1.0 - snout_factor**2 * 0.15

                # Hook: subtle downward curve at tip
                y -= snout_factor**3 * beak_hook

                # Lower jaw drops slightly below upper (mouth line)
                if sy < -0.05:
                    jaw_drop = snout_factor**2 * 0.03 * min(1, abs(sy) / 0.3)
                    y -= jaw_drop

            # --- 5. Posterior taper (neck transition) ---
            back = max(0, -sz) / (head_length / 2)  # 0 at front, 1 at back
            if back > 0.5:
                neck_taper = 1.0 - (back - 0.5) * 0.4
                x *= neck_taper
                y *= neck_taper

            # --- UV coordinates ---
            # Scute-centered: beak at center, sides flanking
            # t_lon=0.5 is lon=0 (+Z, front/beak) → u=0.5 (center of UV)
            u = t_lon
            v = t_lat

            verts.append([x, y, z])
            uvs.append([u, v])

    verts = np.array(verts, dtype=np.float32)
    uvs = np.array(uvs, dtype=np.float32)

    # Build faces
    faces = []
    for i in range(n_rings):
        for j in range(n_segments):
            v00 = i * (n_segments + 1) + j
            v10 = (i + 1) * (n_segments + 1) + j
            v01 = i * (n_segments + 1) + (j + 1)
            v11 = (i + 1) * (n_segments + 1) + (j + 1)
            faces.append([v00, v10, v01])
            faces.append([v10, v11, v01])

    faces = np.array(faces, dtype=np.int64)
    return verts, faces, uvs


def save_obj(path: Path, verts: np.ndarray, faces: np.ndarray):
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {float(v[0]):.6f} {float(v[1]):.6f} {float(v[2]):.6f}\n")
        for face in faces:
            f.write(f"f {int(face[0]) + 1} {int(face[1]) + 1} {int(face[2]) + 1}\n")


def render_views(verts, faces, device="cuda", image_size=512):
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
    faces_t = torch.tensor(faces, dtype=torch.long, device=device).unsqueeze(0)
    textures = TexturesVertex(verts_features=torch.ones_like(verts_t) * 0.65)
    mesh = Meshes(verts=verts_t, faces=faces_t, textures=textures)

    raster_settings = RasterizationSettings(
        image_size=image_size, blur_radius=0.0, faces_per_pixel=1
    )

    views = [
        ("Front", 0, 0),
        ("3/4 Left", 45, 10),
        ("Left Side", 90, 0),
        ("Top", 0, 75),
        ("3/4 Right", -45, 10),
        ("3/4 Top-Left", 45, 40),
    ]

    renders = []
    for name, az, el in views:
        R, T = look_at_view_transform(dist=1.8, elev=el, azim=az)
        cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=35)
        lights = PointLights(
            device=device,
            location=[[1.5, 2.0, 2.0]],
            ambient_color=[[0.4, 0.4, 0.4]],
            diffuse_color=[[0.6, 0.6, 0.6]],
        )
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
            shader=SoftPhongShader(device=device, cameras=cameras, lights=lights),
        )
        image = renderer(mesh)[0, ..., :3].cpu().numpy()
        renders.append((name, image))

    return renders


def main():
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # --- Default mesh (average adult loggerhead) ---
    verts, faces, uvs = create_turtle_head()
    print(f"Default mesh: {len(verts)} verts, {len(faces)} faces")
    print(f"  X (width):  [{verts[:, 0].min():.3f}, {verts[:, 0].max():.3f}]")
    print(f"  Y (height): [{verts[:, 1].min():.3f}, {verts[:, 1].max():.3f}]")
    print(f"  Z (length): [{verts[:, 2].min():.3f}, {verts[:, 2].max():.3f}]")

    save_obj(OUTPUT_DIR / "turtle_head_v2.obj", verts, faces)

    # Render 6 views
    renders = render_views(verts, faces, device=device)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for idx, (name, image) in enumerate(renders):
        ax = axes[idx // 3, idx % 3]
        ax.imshow(image)
        ax.set_title(name, fontsize=14)
        ax.axis("off")
    plt.suptitle(
        "Loggerhead Turtle Head (anatomical proportions)\nHW/HL=0.82, HH/HL=0.62, beak=30% of HL",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "turtle_head_v2_views.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: turtle_head_v2_views.png")

    # --- Parameter variations ---
    variations = [
        ("Male (wide, muscular)", dict(head_width=0.92, temporal_bulge=0.12)),
        ("Female (narrow)", dict(head_width=0.75, temporal_bulge=0.02)),
        ("Prominent snout", dict(beak_length=0.28, beak_width=0.55)),
        ("Blunt snout (worn)", dict(beak_length=0.10, beak_hook=0.06, beak_width=0.55)),
        ("Flat crown", dict(top_flatness=0.35, head_height=0.55)),
    ]

    fig2, axes2 = plt.subplots(len(variations), 3, figsize=(12, 4 * len(variations)))
    for row, (label, params) in enumerate(variations):
        v, f, uv = create_turtle_head(**params)
        views = render_views(v, f, device=device)
        for col, view_idx in enumerate([0, 1, 2]):  # front, 3/4, side
            axes2[row, col].imshow(views[view_idx][1])
            if col == 0:
                axes2[row, col].set_title(f"{label}\n{views[view_idx][0]}", fontsize=10)
            else:
                axes2[row, col].set_title(views[view_idx][0], fontsize=10)
            axes2[row, col].axis("off")

    plt.suptitle("Anatomical Parameter Variations", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "turtle_head_v2_variations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: turtle_head_v2_variations.png")

    # --- Side-by-side with real turtle photo ---
    # Load a real turtle image for visual comparison
    from PIL import Image as PILImage
    import pandas as pd

    metadata_path = Path(
        "~/scratch/animalclef-2026/data/animal-clef-2026/metadata.csv"
    ).expanduser()
    data_root = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()
    df = pd.read_csv(metadata_path)
    turtles = df[(df["dataset"] == "SeaTurtleID2022") & (df["split"] == "train")]

    fig3, axes3 = plt.subplots(3, 2, figsize=(10, 12))
    orientations_to_show = [
        ("left", 90, 0, "Left Side"),
        ("front", 0, 0, "Front"),
        ("topleft", 45, 30, "3/4 Top-Left"),
    ]

    for row, (orient, az, el, view_name) in enumerate(orientations_to_show):
        # Find a large real image
        subset = turtles[turtles["orientation"] == orient]
        real_img = None
        for _, r in subset.sample(n=min(30, len(subset)), random_state=42).iterrows():
            p = data_root / r["path"]
            if p.exists():
                img = PILImage.open(p)
                if min(img.size) >= 250:
                    real_img = np.array(img.convert("RGB"))
                    break

        if real_img is not None:
            axes3[row, 0].imshow(real_img)
        axes3[row, 0].set_title(f"Real ({orient})", fontsize=12)
        axes3[row, 0].axis("off")

        # Render mesh from matching angle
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
        faces_t = torch.tensor(faces, dtype=torch.long, device=device).unsqueeze(0)
        textures = TexturesVertex(verts_features=torch.ones_like(verts_t) * 0.65)
        mesh = Meshes(verts=verts_t, faces=faces_t, textures=textures)
        R, T = look_at_view_transform(dist=1.8, elev=el, azim=az)
        cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=35)
        lights = PointLights(
            device=device,
            location=[[1.5, 2.0, 2.0]],
            ambient_color=[[0.4, 0.4, 0.4]],
            diffuse_color=[[0.6, 0.6, 0.6]],
        )
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(
                cameras=cameras,
                raster_settings=RasterizationSettings(
                    image_size=512, blur_radius=0.0, faces_per_pixel=1
                ),
            ),
            shader=SoftPhongShader(device=device, cameras=cameras, lights=lights),
        )
        render_img = renderer(mesh)[0, ..., :3].cpu().numpy()

        axes3[row, 1].imshow(render_img)
        axes3[row, 1].set_title(f"Mesh ({view_name})", fontsize=12)
        axes3[row, 1].axis("off")

    plt.suptitle("Real Turtle vs. Parameterized Mesh", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "turtle_head_v2_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: turtle_head_v2_comparison.png")

    print("Done.")


if __name__ == "__main__":
    main()
