"""Diagnostic: trace per-image coverage through the extraction pipeline."""

import torch
from pathlib import Path
from gaussian_fusion.fauna import FaunaInference
from gaussian_fusion.extract import (
    subdivide_mesh,
    load_highres_image,
    find_highres_image,
)


def main():
    # Resolve paths relative to this script's location
    script_dir = Path(__file__).parent.parent  # 003-gaussian-texture-fusion/
    repo_root = script_dir.parents[3]  # animalclef-2026/
    prepared = (
        script_dir.parent / "002-lynx-texture-stitching/artifacts/prepared/lynx_006"
    )
    rgb_files = sorted(prepared.glob("*_rgb.png"))
    checkpoint = (
        repo_root
        / "vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"
    )

    fauna = FaunaInference(checkpoint)
    image_256 = fauna.load_image(rgb_files[0])
    outputs = fauna.infer(image_256)

    # Per-image deformed mesh
    mesh = outputs["shape"]
    v_pos = mesh.v_pos[0]
    t_pos_idx = mesh.t_pos_idx[0]
    print(
        f"Per-image deformed mesh: {v_pos.shape[0]} verts, {t_pos_idx.shape[0]} faces"
    )

    # Subdivide deformed mesh
    v_sub, t_sub, n_sub = subdivide_mesh(v_pos, t_pos_idx, levels=2)
    V_sub = v_sub.shape[0]
    print(f"Subdivided deformed: {V_sub} verts, {t_sub.shape[0]} faces")

    # Reference mesh from prior_shape
    prior = outputs["prior_shape"]
    ref_v, ref_t, ref_n = subdivide_mesh(prior.v_pos[0], prior.t_pos_idx[0], levels=2)
    V_ref = ref_v.shape[0]
    print(f"Reference (prior_shape): {V_ref} verts, {ref_t.shape[0]} faces")

    # Spatial extent comparison
    def bbox(v):
        mn = v.min(dim=0).values.cpu()
        mx = v.max(dim=0).values.cpu()
        return mn, mx

    dmn, dmx = bbox(v_sub)
    rmn, rmx = bbox(ref_v)
    print(
        f"\nDeformed bbox: [{dmn[0]:.3f},{dmn[1]:.3f},{dmn[2]:.3f}] to [{dmx[0]:.3f},{dmx[1]:.3f},{dmx[2]:.3f}]"
    )
    print(
        f"Ref bbox:      [{rmn[0]:.3f},{rmn[1]:.3f},{rmn[2]:.3f}] to [{rmx[0]:.3f},{rmx[1]:.3f},{rmx[2]:.3f}]"
    )

    # Rasterize
    import nvdiffrast.torch as dr

    ctx = dr.RasterizeCudaContext()
    mvp = outputs["mvp"]

    # Find highres image
    hr_root = Path("~/scratch/animalclef-2026/data/czechlynx").expanduser()
    image_id = rgb_files[0].stem.replace("_rgb", "")
    hr_path = find_highres_image(image_id, "lynx_006", hr_root)
    print(f"\nHighres image: {hr_path}")

    if hr_path:
        hr_img = load_highres_image(hr_path, device=fauna.device)
    else:
        print("No highres found, using 256x256")
        hr_img = image_256[:, 0, :, :, :]
    _, _, H, W = hr_img.shape
    print(f"Image resolution: {H}x{W}")

    # Rasterize deformed mesh
    v_h = torch.cat(
        [v_sub, torch.ones(V_sub, 1, device=v_sub.device)], dim=-1
    ).unsqueeze(0)
    v_clip = torch.bmm(v_h, mvp.transpose(-1, -2)).float()
    rast, _ = dr.rasterize(ctx, v_clip, t_sub.int(), (H, W))

    face_ids = rast[0, :, :, 3]
    visible = face_ids > 0
    print("\n--- Rasterization Stats ---")
    print(f"Total pixels: {H * W}")
    print(
        f"Visible pixels: {visible.sum().item()} ({100 * visible.float().mean().item():.1f}%)"
    )

    # Barycentric coords
    bary = rast[0, :, :, :2]
    bary_w = 1.0 - bary[..., 0] - bary[..., 1]
    bary_full = torch.stack([bary_w, bary[..., 0], bary[..., 1]], dim=-1)

    # Normals + view direction
    n_batch = n_sub.unsqueeze(0).contiguous()
    nrm_interp, _ = dr.interpolate(n_batch, rast, t_sub.int())
    nrm_interp = nrm_interp[0]

    campos = outputs["campos"]
    pos_interp, _ = dr.interpolate(v_sub.unsqueeze(0).contiguous(), rast, t_sub.int())
    pos_interp = pos_interp[0]
    view_dir = campos[0].unsqueeze(0).unsqueeze(0) - pos_interp
    view_dir = view_dir / (view_dir.norm(dim=-1, keepdim=True) + 1e-8)
    nrm_interp = nrm_interp / (nrm_interp.norm(dim=-1, keepdim=True) + 1e-8)
    cos_weight = (nrm_interp * view_dir).sum(dim=-1).abs()  # abs for inward normals

    # Edge guard analysis
    cos_pass = visible & (cos_weight > 0.1)
    bary_min = bary_full.min(dim=-1).values
    bary_pass = visible & (bary_min > 0.01)
    both_pass = cos_pass & bary_pass

    print("\n--- Edge Guard Stats ---")
    print(f"Visible:                {visible.sum().item()}")
    print(
        f"Pass cos > 0.1:         {cos_pass.sum().item()} (lost {(visible & ~cos_pass).sum().item()})"
    )
    print(
        f"Pass bary_min > 0.01:   {bary_pass.sum().item()} (lost {(visible & ~bary_pass).sum().item()})"
    )
    print(f"Pass both (valid):      {both_pass.sum().item()}")

    # cos_weight distribution for visible pixels
    vis_cos = cos_weight[visible]
    print("\ncos_weight distribution (visible pixels):")
    print(
        f"  min={vis_cos.min().item():.3f}, max={vis_cos.max().item():.3f}, mean={vis_cos.mean().item():.3f}"
    )
    for thresh in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        pct = 100 * (vis_cos > thresh).float().mean().item()
        print(f"  > {thresh}: {pct:.1f}%")

    # Unique colored vertices on per-image mesh
    tri_ids = face_ids.long() - 1
    valid_tri = tri_ids[both_pass]
    v_idx = t_sub[valid_tri]
    unique_verts = set()
    for k in range(3):
        unique_verts.update(v_idx[:, k].cpu().numpy().tolist())
    print("\n--- Vertex Coverage ---")
    print(
        f"Unique colored verts (per-image mesh): {len(unique_verts)} / {V_sub} ({100 * len(unique_verts) / V_sub:.1f}%)"
    )

    # Topology consistency check (no NN transfer needed)
    print("\n--- Topology Consistency ---")
    print(f"Deformed subdivided: {V_sub} verts | Ref subdivided: {V_ref} verts")
    print(f"Match: {'YES' if V_sub == V_ref else 'NO — MISMATCH!'}")

    # Mesh extent for scale context
    extent = (v_sub.max(dim=0).values - v_sub.min(dim=0).values).cpu()
    print(f"\nMesh extent: [{extent[0]:.3f}, {extent[1]:.3f}, {extent[2]:.3f}]")


if __name__ == "__main__":
    main()
