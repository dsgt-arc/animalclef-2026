"""CLI entry points for Gaussian texture fusion pipeline.

Commands:
    gf-extract  — Phase 1: Extract per-vertex colors from high-res images (GPU)
    gf-merge    — Phase 2: Merge per-image vertex colors (CPU)
    gf-render   — Phase 3: Render multiview grids from merged vertex colors (GPU)
"""

from pathlib import Path

import typer
from tqdm import tqdm


# ---------------------------------------------------------------------------
# gf-extract
# ---------------------------------------------------------------------------


def extract_cli(
    prepared_dir: Path = typer.Option(..., help="002's prepared 256x256 images"),
    highres_root: Path = typer.Option(
        ..., help="CzechLynx dataset root with originals"
    ),
    output: Path = typer.Option(
        "artifacts/vertex_colors", help="Output directory for vertex color .npz files"
    ),
    checkpoint: Path = typer.Option(..., help="Fauna checkpoint path (absolute)"),
    individuals: str = typer.Option(
        "", help="Comma-separated individual IDs to process (empty = all)"
    ),
    subdivide_levels: int = typer.Option(2, help="Loop subdivision depth"),
    force: bool = typer.Option(False, help="Re-process even if _vtx_done exists"),
):
    """Extract per-vertex colors from high-res images via Fauna + nvdiffrast."""

    from .extract import (
        extract_vertex_colors,
        find_highres_image,
        load_highres_image,
        save_vertex_colors,
        subdivide_mesh,
    )
    from .fauna import FaunaInference

    # Find individual directories
    individual_dirs = sorted(d for d in prepared_dir.iterdir() if d.is_dir())
    if individuals:
        filter_set = set(individuals.split(","))
        individual_dirs = [d for d in individual_dirs if d.name in filter_set]

    print(f"Found {len(individual_dirs)} individuals to process")

    # Initialize Fauna (lazy — loads on first use)
    fauna = FaunaInference(checkpoint)

    # Fixed-topology pipeline: cache the canonical mesh from the first
    # inference, then use infer_with_canonical() for all subsequent images.
    # This bypasses DMTet's per-image marching (which produces variable vertex
    # counts) and instead deforms the cached canonical mesh via LBS skinning.
    ref_positions = None
    canonical_initialized = False

    for ind_dir in individual_dirs:
        identity = ind_dir.name
        out_dir = output / identity
        sentinel = out_dir / "_vtx_done"

        if sentinel.exists() and not force:
            print(f"Skipping {identity} (already done)")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        # Find prepared images (256x256)
        rgb_files = sorted(ind_dir.glob("*_rgb.png"))
        if not rgb_files:
            print(f"No prepared images for {identity}, skipping")
            continue

        print(f"\n=== Processing {identity}: {len(rgb_files)} images ===")

        for rgb_path in tqdm(rgb_files, desc=identity):
            image_id = rgb_path.stem.replace("_rgb", "")
            npz_path = out_dir / f"{image_id}.npz"

            if npz_path.exists() and not force:
                continue

            # Find high-res original
            highres_path = find_highres_image(image_id, identity, highres_root)
            if highres_path is None:
                print(f"  Warning: no high-res image for {image_id}, skipping")
                continue

            # Run Fauna on 256x256 prepared image.
            # First call: full infer() to cache canonical mesh topology.
            # Subsequent calls: infer_with_canonical() — skips DMTet, deforms
            # the cached canonical mesh via LBS skinning.
            image_256 = fauna.load_image(rgb_path)
            if not canonical_initialized:
                outputs = fauna.infer(image_256)
                canonical_initialized = True
            else:
                outputs = fauna.infer_with_canonical(image_256)

            # Build reference positions on first successful inference
            if ref_positions is None:
                prior = outputs["prior_shape"]
                ref_v, ref_f, _ = subdivide_mesh(
                    prior.v_pos[0], prior.t_pos_idx[0], levels=subdivide_levels
                )
                ref_positions = ref_v
                print(
                    f"  Canonical mesh: {prior.v_pos[0].shape[0]} vertices "
                    f"({ref_positions.shape[0]} after subdivision, "
                    f"{ref_f.shape[0]} faces)"
                )

            # Load high-res original
            highres_img = load_highres_image(highres_path, device=fauna.device)

            # Extract vertex colors (direct vertex indexing, canonical topology)
            result = extract_vertex_colors(
                outputs,
                highres_img,
                fauna.ctx,
                ref_positions=ref_positions,
            )

            save_vertex_colors(result, npz_path)

        # Mark done
        sentinel.touch()
        print(f"Done: {identity}")

    print("\nExtraction complete.")


# ---------------------------------------------------------------------------
# gf-merge
# ---------------------------------------------------------------------------


def merge_cli(
    input: Path = typer.Option(
        "artifacts/vertex_colors", help="Input directory with per-image .npz files"
    ),
    output: Path = typer.Option(
        "artifacts/merged", help="Output directory for merged .npz files"
    ),
    min_confidence: float = typer.Option(0.01, help="Minimum weight threshold"),
):
    """Merge per-image vertex colors into per-individual merged colors."""
    from .merge import merge_vertex_colors, save_merged

    individual_dirs = sorted(d for d in input.iterdir() if d.is_dir())

    print(f"Found {len(individual_dirs)} individuals to merge")

    for ind_dir in individual_dirs:
        identity = ind_dir.name
        npz_files = sorted(ind_dir.glob("*.npz"))

        if not npz_files:
            print(f"No .npz files for {identity}, skipping")
            continue

        print(f"\nMerging {identity}: {len(npz_files)} views")

        merged = merge_vertex_colors(npz_files, min_confidence=min_confidence)

        out_path = output / f"{identity}.npz"
        save_merged(merged, out_path)

        print(f"  Coverage: {100 * merged.coverage:.1f}%, views: {merged.num_views}")

    print("\nMerge complete.")


# ---------------------------------------------------------------------------
# gf-render
# ---------------------------------------------------------------------------


def render_cli(
    merged_dir: Path = typer.Option(..., help="Directory with merged .npz files"),
    output: Path = typer.Option(
        "artifacts/renders", help="Output directory for rendered images"
    ),
    checkpoint: Path = typer.Option(..., help="Fauna checkpoint (for mesh topology)"),
    prepared_dir: Path = typer.Option(
        ..., help="002's prepared dir (for one Fauna forward pass to get mesh)"
    ),
    resolution: int = typer.Option(512, help="Per-view render resolution"),
    subdivide_levels: int = typer.Option(2, help="Must match extract phase"),
):
    """Render multiview grids from merged vertex colors."""
    import torch

    from .extract import subdivide_mesh
    from .fauna import FaunaInference
    from .merge import load_merged
    from .render import render_multiview_grid, save_render

    # Load Fauna to get reference mesh topology
    fauna = FaunaInference(checkpoint)

    # We need one forward pass to get mesh topology
    # Use any prepared image
    all_rgb = sorted(prepared_dir.glob("*/*_rgb.png"))
    if not all_rgb:
        all_rgb = sorted(prepared_dir.glob("*_rgb.png"))
    if not all_rgb:
        print("ERROR: No prepared images found")
        raise typer.Exit(1)

    print(f"Loading Fauna mesh topology from {all_rgb[0].name}...")
    image = fauna.load_image(all_rgb[0])
    outputs = fauna.infer(image)

    # Get subdivided mesh from prior_shape (consistent topology across all images)
    prior_shape = outputs["prior_shape"]
    v_pos_orig = prior_shape.v_pos[0]
    t_pos_idx_orig = prior_shape.t_pos_idx[0]
    _, t_pos_idx_sub, _ = subdivide_mesh(
        v_pos_orig, t_pos_idx_orig, levels=subdivide_levels
    )

    # Render each merged individual
    merged_files = sorted(merged_dir.glob("*.npz"))
    print(f"Found {len(merged_files)} merged files to render")

    for merged_path in merged_files:
        identity = merged_path.stem
        print(f"\nRendering {identity}...")

        merged = load_merged(merged_path)

        # Use merged positions as vertex positions
        v_pos = torch.from_numpy(merged.positions).to(fauna.device)
        vertex_colors = torch.from_numpy(merged.colors).to(fauna.device)

        grid = render_multiview_grid(
            v_pos, t_pos_idx_sub, vertex_colors, fauna.ctx, resolution=resolution
        )

        out_path = output / identity / "MULTIVIEW.png"
        save_render(grid, out_path)
        print(f"  Saved: {out_path}")

    print("\nRendering complete.")


# ---------------------------------------------------------------------------
# Typer entry point wrappers (required for pyproject.toml [project.scripts])
# ---------------------------------------------------------------------------


def extract_main():
    typer.run(extract_cli)


def merge_main():
    typer.run(merge_cli)


def render_main():
    typer.run(render_cli)
