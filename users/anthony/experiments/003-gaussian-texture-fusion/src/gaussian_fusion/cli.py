"""CLI entry points for Gaussian texture fusion pipeline.

Commands:
    gf-canonical — Phase 0: Build consensus canonical mesh (GPU, one-time)
    gf-extract   — Phase 1: Extract surfels from high-res images (GPU)
    gf-fuse      — Phase 2: Gaussian-weighted surfel fusion (CPU)
    gf-render    — Phase 3: Render multiview grids from fused vertex colors (GPU)
"""

from pathlib import Path

import numpy as np
import typer
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Canonical mesh I/O
# ---------------------------------------------------------------------------


def save_canonical(v_pos, t_pos_idx, embedding, path: Path):
    """Save canonical mesh + embedding to npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        v_pos=v_pos.detach().cpu().numpy(),
        t_pos_idx=t_pos_idx.detach().cpu().numpy(),
        embedding=embedding.detach().cpu().numpy(),
    )


def load_canonical(path: Path) -> dict:
    """Load canonical mesh from npz. Returns dict with numpy arrays."""
    data = np.load(path)
    return {
        "v_pos": data["v_pos"],
        "t_pos_idx": data["t_pos_idx"],
        "embedding": data["embedding"],
    }


# ---------------------------------------------------------------------------
# gf-canonical
# ---------------------------------------------------------------------------


def canonical_cli(
    prepared_dir: Path = typer.Option(..., help="Prepared 256x256 images directory"),
    output: Path = typer.Option(
        "artifacts/raw/canonical.npz", help="Output path for canonical mesh .npz"
    ),
    checkpoint: Path = typer.Option(..., help="Fauna checkpoint path (absolute)"),
    individuals: str = typer.Option(
        "", help="Comma-separated individual IDs to include (empty = all)"
    ),
):
    """Build consensus canonical mesh by latent-averaging all images.

    Encodes all images via frozen ViT + memory bank lookup to get per-image
    shape embeddings (128-dim), averages them, and decodes once through DMTet.
    The result is a topology that represents the statistical centroid of all
    views — not biased by any single frame.
    """
    import torch

    from .fauna import FaunaInference

    # Collect all prepared images
    individual_dirs = sorted(d for d in prepared_dir.iterdir() if d.is_dir())
    if individuals:
        filter_set = set(individuals.split(","))
        individual_dirs = [d for d in individual_dirs if d.name in filter_set]

    rgb_files = []
    for ind_dir in individual_dirs:
        rgb_files.extend(sorted(ind_dir.glob("*_rgb.png")))

    if not rgb_files:
        print("ERROR: No prepared images found")
        raise typer.Exit(1)

    print(f"Found {len(rgb_files)} images across {len(individual_dirs)} individuals")

    fauna = FaunaInference(checkpoint)

    # Encode all images → shape embeddings
    print("Encoding images for consensus embedding...")
    all_embeddings = []
    for rgb_path in tqdm(rgb_files, desc="encode"):
        image_256 = fauna.load_image(rgb_path)
        emb = fauna.encode_shape_embedding(image_256)  # (1, 128)
        all_embeddings.append(emb)

    mean_embedding = torch.cat(all_embeddings, dim=0).mean(dim=0)  # (128,)
    print(f"Mean embedding norm: {mean_embedding.norm().item():.4f}")

    # Decode once through DMTet
    canonical = fauna.build_canonical(mean_embedding)

    v_pos = canonical.v_pos[0]
    t_pos_idx = canonical.t_pos_idx[0]
    print(f"Canonical mesh: {v_pos.shape[0]} vertices, {t_pos_idx.shape[0]} faces")

    save_canonical(v_pos, t_pos_idx, mean_embedding, output)
    print(f"Saved: {output}")


# ---------------------------------------------------------------------------
# gf-extract
# ---------------------------------------------------------------------------


def extract_cli(
    prepared_dir: Path = typer.Option(..., help="Prepared 256x256 images directory"),
    highres_root: Path = typer.Option(
        ..., help="CzechLynx dataset root with originals"
    ),
    canonical: Path = typer.Option(
        "artifacts/raw/canonical.npz", help="Canonical mesh from gf-canonical"
    ),
    output: Path = typer.Option(
        "artifacts/raw/surfels", help="Output directory for surfel .npz files"
    ),
    checkpoint: Path = typer.Option(..., help="Fauna checkpoint path (absolute)"),
    metadata_csv: Path = typer.Option(
        None, help="CzechLynx metadata.csv for segmentation masks"
    ),
    individuals: str = typer.Option(
        "", help="Comma-separated individual IDs to process (empty = all)"
    ),
    subdivide_levels: int = typer.Option(2, help="Loop subdivision depth"),
    no_color_norm: bool = typer.Option(
        False, help="Disable affine color normalization"
    ),
    force: bool = typer.Option(False, help="Re-process even if _surfel_done exists"),
):
    """Extract surfels from high-res images via Fauna + nvdiffrast.

    Two-pass pipeline:
      Pass 1 — Detect grayscale images, compute per-image foreground color stats
      Pass 2 — Extract surfels with dual-mesh interpolation, masked + color-normalized
    """

    import torch

    from .color_norm import (
        compute_foreground_stats,
        detect_grayscale,
        normalize_colors,
    )
    from .extract import (
        extract_surfels,
        find_highres_image,
        load_highres_image,
        save_surfels,
        subdivide_mesh,
    )
    from .fauna import FaunaInference
    from .masks import get_foreground_mask, load_mask_index

    # Load pre-computed canonical mesh
    if not canonical.exists():
        print(f"ERROR: Canonical mesh not found at {canonical}")
        print("Run gf-canonical first to build the consensus mesh.")
        raise typer.Exit(1)

    canon_data = load_canonical(canonical)
    print(
        f"Loaded canonical mesh: {canon_data['v_pos'].shape[0]} vertices, "
        f"{canon_data['t_pos_idx'].shape[0]} faces"
    )

    # Find individual directories
    individual_dirs = sorted(d for d in prepared_dir.iterdir() if d.is_dir())
    if individuals:
        filter_set = set(individuals.split(","))
        individual_dirs = [d for d in individual_dirs if d.name in filter_set]

    print(f"Found {len(individual_dirs)} individuals to process")

    # Initialize Fauna and load canonical mesh into it
    fauna = FaunaInference(checkpoint)

    mean_embedding = torch.from_numpy(canon_data["embedding"]).to(fauna.device)
    fauna.build_canonical(mean_embedding)

    # Pre-subdivide canonical mesh
    canon_v = torch.from_numpy(canon_data["v_pos"]).to(fauna.device)
    canon_f = torch.from_numpy(canon_data["t_pos_idx"]).to(fauna.device)
    ref_v, ref_f, _ = subdivide_mesh(canon_v, canon_f, levels=subdivide_levels)
    print(f"Subdivided: {ref_v.shape[0]} vertices, {ref_f.shape[0]} faces")

    for ind_dir in individual_dirs:
        identity = ind_dir.name
        out_dir = output / identity
        sentinel = out_dir / "_surfel_done"

        if sentinel.exists() and not force:
            print(f"Skipping {identity} (already done)")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        rgb_files = sorted(ind_dir.glob("*_rgb.png"))
        if not rgb_files:
            print(f"No prepared images for {identity}, skipping")
            continue

        print(f"\n=== Processing {identity}: {len(rgb_files)} images ===")

        # Load mask index if metadata CSV provided
        mask_index = None
        if metadata_csv and metadata_csv.exists():
            mask_index = load_mask_index(metadata_csv, identity=identity)
            print(f"  Loaded {len(mask_index.masks)} masks from metadata")

        # --- Pass 1: detect grayscale + compute color stats ---
        print("  Pass 1: color statistics...")
        image_stats = {}  # image_id -> (mean, std, is_gray)
        for rgb_path in tqdm(rgb_files, desc=f"{identity} stats", leave=False):
            image_id = rgb_path.stem.replace("_rgb", "")
            highres_path = find_highres_image(image_id, identity, highres_root)
            if highres_path is None:
                continue

            highres_img = load_highres_image(highres_path, device=torch.device("cpu"))
            img_np = highres_img[0].permute(1, 2, 0).numpy()  # [H, W, 3]

            # Get foreground mask for stats
            fg_mask = None
            if mask_index is not None:
                fg_mask = get_foreground_mask(
                    mask_index,
                    image_id,
                    target_size=(img_np.shape[0], img_np.shape[1]),
                )

            is_gray = detect_grayscale(img_np, mask=fg_mask)
            mean, std = compute_foreground_stats(img_np, mask=fg_mask)
            image_stats[image_id] = (mean, std, is_gray)

        # Compute reference stats from non-grayscale images
        color_images = {k: v for k, v in image_stats.items() if not v[2]}
        n_gray = sum(1 for v in image_stats.values() if v[2])
        n_color = len(color_images)
        print(f"  {n_color} color images, {n_gray} grayscale (excluded from ref)")

        ref_mean = None
        ref_std = None
        if color_images:
            all_means = np.array([v[0] for v in color_images.values()])
            all_stds = np.array([v[1] for v in color_images.values()])
            ref_mean = np.median(all_means, axis=0)
            ref_std = np.median(all_stds, axis=0)
            print(f"  Reference: mean={ref_mean}, std={ref_std}")

        # --- Pass 2: extract surfels ---
        print("  Pass 2: surfel extraction...")
        n_extracted = 0
        n_skipped_gray = 0

        for rgb_path in tqdm(rgb_files, desc=identity):
            image_id = rgb_path.stem.replace("_rgb", "")
            npz_path = out_dir / f"{image_id}.npz"

            if npz_path.exists() and not force:
                n_extracted += 1
                continue

            # Skip grayscale images
            stats = image_stats.get(image_id)
            if stats is None:
                continue
            _, _, is_gray = stats
            if is_gray:
                n_skipped_gray += 1
                continue

            highres_path = find_highres_image(image_id, identity, highres_root)
            if highres_path is None:
                print(f"  Warning: no high-res image for {image_id}, skipping")
                continue

            # Get foreground mask
            fg_mask = None
            if mask_index is not None:
                highres_img_tmp = load_highres_image(highres_path, device=fauna.device)
                _, _, h, w = highres_img_tmp.shape
                fg_mask = get_foreground_mask(mask_index, image_id, target_size=(h, w))
                del highres_img_tmp

            # Build color normalization function
            color_norm_fn = None
            if ref_mean is not None and not no_color_norm:
                src_mean, src_std, _ = image_stats[image_id]

                def color_norm_fn(
                    pixels, _sm=src_mean, _ss=src_std, _rm=ref_mean, _rs=ref_std
                ):
                    return normalize_colors(pixels, _sm, _ss, _rm, _rs)

            # Run Fauna with canonical topology
            image_256 = fauna.load_image(rgb_path)
            outputs = fauna.infer_with_canonical(image_256)

            highres_img = load_highres_image(highres_path, device=fauna.device)

            cloud = extract_surfels(
                outputs,
                highres_img,
                fauna.ctx,
                canonical_v_pos=ref_v,
                canonical_t_pos_idx=ref_f,
                foreground_mask=fg_mask,
                color_norm_fn=color_norm_fn,
                subdivide_levels=subdivide_levels,
            )

            if cloud is not None:
                cloud.image_id = image_id
                save_surfels(cloud, npz_path)
                n_extracted += 1

        sentinel.touch()
        print(f"  Done: {n_extracted} extracted, {n_skipped_gray} gray skipped")

    print("\nExtraction complete.")


# ---------------------------------------------------------------------------
# gf-fuse
# ---------------------------------------------------------------------------


def fuse_cli(
    input: Path = typer.Option(
        "artifacts/raw/surfels", help="Input directory with surfel .npz files"
    ),
    output: Path = typer.Option(
        "artifacts/processed/merged", help="Output directory for fused .npz files"
    ),
    canonical: Path = typer.Option(
        "artifacts/raw/canonical.npz", help="Canonical mesh from gf-canonical"
    ),
    sigma: float = typer.Option(0.005, help="Gaussian kernel bandwidth"),
    k_neighbors: int = typer.Option(32, help="Number of nearest surfels per vertex"),
    min_confidence: float = typer.Option(0.01, help="Minimum weight threshold"),
    subdivide_levels: int = typer.Option(2, help="Must match extract phase"),
):
    """Fuse surfel clouds into per-vertex colors via Gaussian-weighted averaging."""
    import torch

    from .extract import subdivide_mesh
    from .fuse import fuse_surfels, save_fused

    # Load canonical mesh and subdivide to get vertex positions
    if not canonical.exists():
        print(f"ERROR: Canonical mesh not found at {canonical}")
        raise typer.Exit(1)

    canon_data = load_canonical(canonical)
    canon_v = torch.from_numpy(canon_data["v_pos"])
    canon_f = torch.from_numpy(canon_data["t_pos_idx"])
    ref_v, _, _ = subdivide_mesh(canon_v, canon_f, levels=subdivide_levels)
    canonical_v_pos = ref_v.numpy()

    print(f"Canonical mesh: {canonical_v_pos.shape[0]} vertices (after subdivision)")

    individual_dirs = sorted(d for d in input.iterdir() if d.is_dir())
    print(f"Found {len(individual_dirs)} individuals to fuse")

    for ind_dir in individual_dirs:
        identity = ind_dir.name
        npz_files = sorted(ind_dir.glob("*.npz"))

        if not npz_files:
            print(f"No surfel files for {identity}, skipping")
            continue

        print(f"\nFusing {identity}: {len(npz_files)} surfel clouds")

        result = fuse_surfels(
            npz_files,
            canonical_v_pos=canonical_v_pos,
            sigma=sigma,
            k_neighbors=k_neighbors,
            min_confidence=min_confidence,
        )

        out_path = output / f"{identity}.npz"
        save_fused(result, out_path)

        print(f"  Coverage: {100 * result.coverage:.1f}%, views: {result.num_views}")

    print("\nFusion complete.")


# ---------------------------------------------------------------------------
# gf-render
# ---------------------------------------------------------------------------


def render_cli(
    merged_dir: Path = typer.Option(..., help="Directory with merged .npz files"),
    output: Path = typer.Option(
        "artifacts/output/renders", help="Output directory for rendered images"
    ),
    canonical: Path = typer.Option(
        "artifacts/raw/canonical.npz", help="Canonical mesh from gf-canonical"
    ),
    resolution: int = typer.Option(512, help="Per-view render resolution"),
    subdivide_levels: int = typer.Option(2, help="Must match extract phase"),
):
    """Render multiview grids from fused vertex colors."""
    import nvdiffrast.torch as dr
    import torch

    from .extract import subdivide_mesh
    from .fuse import load_fused
    from .render import render_multiview_grid, save_render

    # Load canonical mesh (no Fauna needed for rendering!)
    if not canonical.exists():
        print(f"ERROR: Canonical mesh not found at {canonical}")
        raise typer.Exit(1)

    canon_data = load_canonical(canonical)
    canon_v = torch.from_numpy(canon_data["v_pos"]).cuda()
    canon_f = torch.from_numpy(canon_data["t_pos_idx"]).cuda()
    _, t_pos_idx_sub, _ = subdivide_mesh(canon_v, canon_f, levels=subdivide_levels)

    print(
        f"Canonical mesh: {canon_v.shape[0]} vertices "
        f"({t_pos_idx_sub.shape[0]} faces after subdivision)"
    )

    ctx = dr.RasterizeCudaContext()

    merged_files = sorted(merged_dir.glob("*.npz"))
    print(f"Found {len(merged_files)} merged files to render")

    for merged_path in merged_files:
        identity = merged_path.stem
        print(f"\nRendering {identity}...")

        fused = load_fused(merged_path)

        v_pos = torch.from_numpy(fused.positions).cuda()
        vertex_colors = torch.from_numpy(fused.colors).cuda()

        grid = render_multiview_grid(
            v_pos, t_pos_idx_sub, vertex_colors, ctx, resolution=resolution
        )

        out_path = output / identity / "MULTIVIEW.png"
        save_render(grid, out_path)
        print(f"  Saved: {out_path}")

    print("\nRendering complete.")


# ---------------------------------------------------------------------------
# gf-render-surfels
# ---------------------------------------------------------------------------


def render_surfels_cli(
    surfels_dir: Path = typer.Option(
        "artifacts/raw/surfels", help="Directory with surfel .npz files"
    ),
    output: Path = typer.Option(
        "artifacts/output/renders_surfels", help="Output directory for rendered images"
    ),
    resolution: int = typer.Option(512, help="Per-view render resolution"),
    point_size: int = typer.Option(3, help="Splat radius in pixels (scatter mode)"),
    pytorch3d: bool = typer.Option(
        False, help="Use PyTorch3D PointsRenderer (alpha-composited splatting)"
    ),
    radius: float = typer.Option(0.0, help="PyTorch3D splat radius (0 = auto)"),
    points_per_pixel: int = typer.Option(8, help="PyTorch3D max points per pixel"),
):
    """Render surfel point clouds directly — no vertex fusion, no spatial blur."""
    import torch

    from .extract import linear_to_srgb, load_surfels
    from .render import save_render

    individual_dirs = sorted(d for d in surfels_dir.iterdir() if d.is_dir())
    print(f"Found {len(individual_dirs)} individuals to render")

    for ind_dir in individual_dirs:
        identity = ind_dir.name
        npz_files = sorted(ind_dir.glob("*.npz"))

        if not npz_files:
            print(f"No surfel files for {identity}, skipping")
            continue

        print(f"\nRendering {identity}: {len(npz_files)} surfel clouds")

        # Concatenate all surfel clouds
        all_pos = []
        all_color = []

        for path in npz_files:
            cloud = load_surfels(path)
            if cloud.canonical_pos.shape[0] == 0:
                continue
            all_pos.append(cloud.canonical_pos)
            all_color.append(cloud.color)  # linear RGB

        if not all_pos:
            print("  No valid surfels, skipping")
            continue

        positions = torch.from_numpy(np.concatenate(all_pos, axis=0)).cuda()
        colors_linear = torch.from_numpy(np.concatenate(all_color, axis=0)).cuda()
        colors_srgb = linear_to_srgb(colors_linear).clamp(0, 1)

        print(f"  Total surfels: {positions.shape[0]:,}")

        if pytorch3d:
            from .render import render_surfel_multiview_grid_pytorch3d

            r = radius if radius > 0 else None
            grid = render_surfel_multiview_grid_pytorch3d(
                positions,
                colors_srgb,
                resolution=resolution,
                radius=r,
                points_per_pixel=points_per_pixel,
            )
        else:
            from .render import render_surfel_multiview_grid

            grid = render_surfel_multiview_grid(
                positions,
                colors_srgb,
                resolution=resolution,
                point_size=point_size,
            )

        out_path = output / identity / "MULTIVIEW.png"
        save_render(grid, out_path)
        print(f"  Saved: {out_path}")

    print("\nRendering complete.")


# ---------------------------------------------------------------------------
# Typer entry point wrappers (required for pyproject.toml [project.scripts])
# ---------------------------------------------------------------------------


def canonical_main():
    typer.run(canonical_cli)


def extract_main():
    typer.run(extract_cli)


def fuse_main():
    typer.run(fuse_cli)


def render_main():
    typer.run(render_cli)


def render_surfels_main():
    typer.run(render_surfels_cli)
