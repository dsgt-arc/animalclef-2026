"""Round-trip reconstruction diagnostic.

Extracts surfels from a single image and renders them back from the
original Fauna camera pose.  Compares:
  1. Original high-res image
  2. Surfel scatter render (deformed positions + Fauna MVP)
  3. Surfel PyTorch3D render (canonical positions + orbit camera)

Usage (from experiment root, on GPU node):
    python scripts/roundtrip_diagnostic.py \
        --image-id img_20668 \
        --identity lynx_006
"""

from pathlib import Path

import numpy as np
import torch
import typer
from PIL import Image


def main(
    image_id: str = typer.Option(..., help="e.g. img_20668"),
    identity: str = typer.Option("lynx_006", help="Individual ID"),
    canonical: Path = typer.Option("artifacts/raw/canonical.npz"),
    checkpoint: Path = typer.Option(..., help="Fauna checkpoint (absolute path)"),
    prepared_dir: Path = typer.Option(..., help="Prepared 256x256 images"),
    highres_root: Path = typer.Option(..., help="CzechLynx dataset root"),
    metadata_csv: Path = typer.Option(None, help="metadata.csv for masks"),
    output: Path = typer.Option("artifacts/output/roundtrip", help="Output directory"),
    resolution: int = typer.Option(512, help="Render resolution"),
    subdivide_levels: int = typer.Option(2),
):
    import nvdiffrast.torch as dr

    from gaussian_fusion.cli import load_canonical
    from gaussian_fusion.extract import (
        extract_surfels,
        find_highres_image,
        linear_to_srgb,
        load_highres_image,
        subdivide_mesh,
    )
    from gaussian_fusion.fauna import FaunaInference
    from gaussian_fusion.masks import get_foreground_mask, load_mask_index
    from gaussian_fusion.render import render_surfel_cloud, save_render

    device = torch.device("cuda")

    # Load canonical mesh
    canon_data = load_canonical(canonical)
    canon_v = torch.from_numpy(canon_data["v_pos"]).to(device)
    canon_f = torch.from_numpy(canon_data["t_pos_idx"]).to(device)
    ref_v, ref_f, _ = subdivide_mesh(canon_v, canon_f, levels=subdivide_levels)
    print(f"Canonical mesh: {ref_v.shape[0]} vertices")

    # Initialize Fauna
    fauna = FaunaInference(checkpoint)
    mean_embedding = torch.from_numpy(canon_data["embedding"]).to(fauna.device)
    fauna.build_canonical(mean_embedding)

    # Load prepared image and run Fauna to get MVP
    rgb_path = prepared_dir / identity / f"{image_id}_rgb.png"
    if not rgb_path.exists():
        print(f"ERROR: Prepared image not found: {rgb_path}")
        raise typer.Exit(1)

    image_256 = fauna.load_image(rgb_path)
    outputs = fauna.infer_with_canonical(image_256)
    mvp = outputs["mvp"]  # [1, 4, 4]
    print(f"Got Fauna MVP for {image_id}")

    # Load high-res image
    highres_path = find_highres_image(image_id, identity, highres_root)
    if highres_path is None:
        print(f"ERROR: No high-res image for {image_id}")
        raise typer.Exit(1)
    highres_img = load_highres_image(highres_path, device=device)
    _, _, h, w = highres_img.shape
    print(f"High-res image: {w}x{h}")

    # Load mask
    fg_mask = None
    if metadata_csv and metadata_csv.exists():
        mask_index = load_mask_index(metadata_csv, identity=identity)
        fg_mask = get_foreground_mask(mask_index, image_id, target_size=(h, w))
        if fg_mask is not None:
            print("Loaded foreground mask")

    # Extract surfels (no color norm)
    ctx = dr.RasterizeCudaContext()
    cloud = extract_surfels(
        outputs,
        highres_img,
        ctx,
        canonical_v_pos=ref_v,
        canonical_t_pos_idx=ref_f,
        foreground_mask=fg_mask,
        color_norm_fn=None,
        subdivide_levels=subdivide_levels,
    )

    if cloud is None:
        print("ERROR: No valid surfels extracted")
        raise typer.Exit(1)

    print(f"Extracted {cloud.canonical_pos.shape[0]} surfels")

    # Also extract deformed positions for roundtrip rendering.
    # Re-rasterize deformed mesh to get per-pixel deformed positions,
    # then gather at the same valid pixel locations.
    mesh = outputs["shape"]
    v_pos_def, t_pos_idx_sub, _ = subdivide_mesh(
        mesh.v_pos[0], mesh.t_pos_idx[0], levels=subdivide_levels
    )
    V_sub = v_pos_def.shape[0]
    v_pos_h = torch.cat(
        [v_pos_def, torch.ones(V_sub, 1, device=device)], dim=-1
    ).unsqueeze(0)
    v_clip = torch.bmm(v_pos_h, mvp.transpose(-1, -2)).float()
    faces_int = t_pos_idx_sub.int()
    rast, _ = dr.rasterize(ctx, v_clip, faces_int, (h, w))

    # Interpolate deformed positions at rasterized pixels
    def_pos_batch = v_pos_def.unsqueeze(0).contiguous()
    def_pos_interp, _ = dr.interpolate(def_pos_batch, rast, faces_int)
    def_pos_interp = def_pos_interp[0]  # [H, W, 3]

    # Build validity mask matching extract_surfels logic
    face_ids = rast[0, :, :, 3]
    visible = face_ids > 0
    if fg_mask is not None:
        fg_mask_t = torch.from_numpy(fg_mask).to(device=device, dtype=torch.bool)
        visible = visible & fg_mask_t

    bary = rast[0, :, :, :2]
    bary_w = 1.0 - bary[..., 0] - bary[..., 1]
    bary_full = torch.stack([bary_w, bary[..., 0], bary[..., 1]], dim=-1)
    bary_min = bary_full.min(dim=-1).values
    valid = visible & (bary_min > 0.01)

    # Viewing angle filter (same as extract_surfels)
    def_nrm = subdivide_mesh(mesh.v_pos[0], mesh.t_pos_idx[0], levels=subdivide_levels)[
        2
    ]
    if def_nrm is None:
        from gaussian_fusion.extract import _compute_vertex_normals

        def_nrm = _compute_vertex_normals(v_pos_def, t_pos_idx_sub)
    def_nrm_batch = def_nrm.unsqueeze(0).contiguous()
    def_nrm_interp, _ = dr.interpolate(def_nrm_batch, rast, faces_int)
    def_nrm_interp = def_nrm_interp[0]
    def_nrm_interp = def_nrm_interp / (def_nrm_interp.norm(dim=-1, keepdim=True) + 1e-8)

    campos = outputs["campos"]
    view_dir = campos[0].unsqueeze(0).unsqueeze(0) - def_pos_interp
    view_dir = view_dir / (view_dir.norm(dim=-1, keepdim=True) + 1e-8)
    cos_weight = (def_nrm_interp * view_dir).sum(dim=-1).abs()
    valid = valid & (cos_weight > 0.2)

    # Gather deformed positions at valid pixels
    deformed_pos = def_pos_interp[valid]  # [N, 3]
    print(f"Deformed positions: {deformed_pos.shape[0]}")

    # Surfel colors (linear → sRGB)
    colors_linear = torch.from_numpy(cloud.color).to(device)
    colors_srgb = linear_to_srgb(colors_linear).clamp(0, 1)

    # Truncate to match (valid mask should produce same count as cloud)
    n = min(deformed_pos.shape[0], colors_srgb.shape[0])
    deformed_pos = deformed_pos[:n]
    colors_srgb = colors_srgb[:n]

    # --- Render 1: Scatter render with deformed positions + Fauna MVP ---
    mvp_render = mvp[0]  # [4, 4]
    scatter_render = render_surfel_cloud(
        deformed_pos,
        colors_srgb,
        mvp_render,
        (resolution, resolution),
        point_size=3,
    )
    scatter_np = (scatter_render.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)

    # --- Render 2: PyTorch3D with canonical positions + orbit camera ---
    pytorch3d_np = None
    try:
        from gaussian_fusion.render import (
            make_orbit_camera_pytorch3d,
            render_surfels_pytorch3d,
        )

        canon_pos = torch.from_numpy(cloud.canonical_pos).to(device)
        canon_colors = colors_srgb[: canon_pos.shape[0]]

        # Pick a reasonable orbit view (front-right)
        v_min = canon_pos.min(dim=0).values
        v_max = canon_pos.max(dim=0).values
        center = ((v_min + v_max) / 2).cpu().tolist()
        extent = (v_max - v_min).cpu()
        distance = max(extent[0], extent[1], extent[2]).item() * 2.5

        cameras = make_orbit_camera_pytorch3d(
            center,
            distance,
            azimuth_deg=45,
            elevation_deg=15,
            fov_deg=25,
            resolution=resolution,
            device=device,
        )
        pytorch3d_render = render_surfels_pytorch3d(
            canon_pos,
            canon_colors,
            cameras,
            resolution=resolution,
        )
        pytorch3d_np = (pytorch3d_render.cpu().clamp(0, 1).numpy() * 255).astype(
            np.uint8
        )
    except Exception as e:
        print(f"PyTorch3D render failed: {e}")

    # --- Build comparison image ---
    original_pil = Image.open(highres_path).convert("RGB")
    original_resized = original_pil.resize((resolution, resolution), Image.LANCZOS)
    original_np = np.array(original_resized)

    panels = [original_np, scatter_np]
    if pytorch3d_np is not None:
        panels.append(pytorch3d_np)

    comparison = np.concatenate(panels, axis=1)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    out_path = output / f"{image_id}_roundtrip.png"
    save_render(comparison, out_path)
    print(f"Saved comparison: {out_path}")

    # Save individual panels
    save_render(scatter_np, output / f"{image_id}_scatter.png")
    if pytorch3d_np is not None:
        save_render(pytorch3d_np, output / f"{image_id}_pytorch3d.png")
    print("Done.")


if __name__ == "__main__":
    typer.run(main)
