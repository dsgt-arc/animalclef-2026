"""CLI entry points for Gaussian texture fusion pipeline.

Commands:
    gf-canonical — Phase 0: Build consensus canonical mesh (GPU, one-time)
    gf-extract   — Phase 1: Extract per-vertex colors from high-res images (GPU)
    gf-merge     — Phase 2: Merge per-image vertex colors (CPU)
    gf-render    — Phase 3: Render multiview grids from merged vertex colors (GPU)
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
        "artifacts/canonical.npz", help="Output path for canonical mesh .npz"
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
        "artifacts/canonical.npz", help="Canonical mesh from gf-canonical"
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

    import torch

    from .extract import (
        extract_vertex_colors,
        find_highres_image,
        load_highres_image,
        save_vertex_colors,
        subdivide_mesh,
    )
    from .fauna import FaunaInference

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

    # Build canonical mesh from saved embedding — this runs DMTet once with
    # the exact same embedding used during gf-canonical, producing an
    # identical mesh topology.
    mean_embedding = torch.from_numpy(canon_data["embedding"]).to(fauna.device)
    fauna.build_canonical(mean_embedding)

    # Pre-subdivide canonical mesh for reference positions
    canon_v = torch.from_numpy(canon_data["v_pos"]).to(fauna.device)
    canon_f = torch.from_numpy(canon_data["t_pos_idx"]).to(fauna.device)
    ref_v, ref_f, _ = subdivide_mesh(canon_v, canon_f, levels=subdivide_levels)
    ref_positions = ref_v
    print(f"Subdivided: {ref_positions.shape[0]} vertices, {ref_f.shape[0]} faces")

    for ind_dir in individual_dirs:
        identity = ind_dir.name
        out_dir = output / identity
        sentinel = out_dir / "_vtx_done"

        if sentinel.exists() and not force:
            print(f"Skipping {identity} (already done)")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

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

            highres_path = find_highres_image(image_id, identity, highres_root)
            if highres_path is None:
                print(f"  Warning: no high-res image for {image_id}, skipping")
                continue

            # Run Fauna with canonical topology (skips DMTet, LBS skinning only)
            image_256 = fauna.load_image(rgb_path)
            outputs = fauna.infer_with_canonical(image_256)

            highres_img = load_highres_image(highres_path, device=fauna.device)

            result = extract_vertex_colors(
                outputs,
                highres_img,
                fauna.ctx,
                ref_positions=ref_positions,
            )

            save_vertex_colors(result, npz_path)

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
    canonical: Path = typer.Option(
        "artifacts/canonical.npz", help="Canonical mesh from gf-canonical"
    ),
    resolution: int = typer.Option(512, help="Per-view render resolution"),
    subdivide_levels: int = typer.Option(2, help="Must match extract phase"),
):
    """Render multiview grids from merged vertex colors."""
    import nvdiffrast.torch as dr
    import torch

    from .extract import subdivide_mesh
    from .merge import load_merged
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

        merged = load_merged(merged_path)

        v_pos = torch.from_numpy(merged.positions).cuda()
        vertex_colors = torch.from_numpy(merged.colors).cuda()

        grid = render_multiview_grid(
            v_pos, t_pos_idx_sub, vertex_colors, ctx, resolution=resolution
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


def merge_main():
    typer.run(merge_cli)


def render_main():
    typer.run(render_cli)
