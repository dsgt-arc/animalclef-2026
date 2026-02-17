"""Sharpness vs. N-views diagnostic.

Tests whether multi-view pose misalignment causes spot smearing by
measuring image sharpness (Laplacian variance on foreground pixels)
as the number of combined surfel views increases.

Usage (from experiment root, on GPU node):
    python scripts/sharpness_vs_nviews.py --identity lynx_006
"""

from pathlib import Path

import numpy as np
import torch
import typer


def main(
    identity: str = typer.Option("lynx_006", help="Individual ID"),
    surfels_dir: Path = typer.Option(
        "artifacts/raw/surfels", help="Directory containing surfel .npz files"
    ),
    output: Path = typer.Option(
        "artifacts/output/sharpness_diagnostic", help="Output directory"
    ),
    resolution: int = typer.Option(512, help="Render resolution"),
    point_size: int = typer.Option(3, help="Scatter point size in pixels"),
    azimuth: float = typer.Option(45.0, help="Fixed viewpoint azimuth (degrees)"),
    elevation: float = typer.Option(15.0, help="Fixed viewpoint elevation (degrees)"),
    n_trials: int = typer.Option(3, help="Random subset trials per N-level"),
    seed: int = typer.Option(42, help="Random seed"),
    high_contrast: bool = typer.Option(
        False, help="Convert surfels to grayscale + hard contrast before rendering"
    ),
    contrast_gain: float = typer.Option(
        10.0, help="Contrast sigmoid gain (higher = more binary)"
    ),
):
    import csv

    import cv2
    import matplotlib.pyplot as plt

    from gaussian_fusion.extract import linear_to_srgb, load_surfels
    from gaussian_fusion.render import make_orbit_mvp, render_surfel_cloud, save_render

    rng = np.random.default_rng(seed)

    # 1. Load all surfel files for this identity
    surfel_dir = Path(surfels_dir) / identity
    npz_files = sorted(surfel_dir.glob("*.npz"))
    if not npz_files:
        print(f"ERROR: No surfel files found in {surfel_dir}")
        raise typer.Exit(1)

    print(f"Found {len(npz_files)} surfel files for {identity}")

    clouds = []
    for f in npz_files:
        cloud = load_surfels(f)
        clouds.append(cloud)
        print(f"  {f.name}: {cloud.canonical_pos.shape[0]} surfels")

    total_views = len(clouds)

    # 2. Compute camera MVP once from the full point cloud (consistent framing)
    device = torch.device("cuda")
    all_pos = np.concatenate([c.canonical_pos for c in clouds], axis=0)
    all_pos_t = torch.from_numpy(all_pos).to(device)

    v_min = all_pos_t.min(dim=0).values
    v_max = all_pos_t.max(dim=0).values
    center = ((v_min + v_max) / 2).cpu().tolist()
    extent = (v_max - v_min).cpu()
    distance = max(extent[0], extent[1], extent[2]).item() * 2.5

    mvp = make_orbit_mvp(center, distance, azimuth, elevation_deg=elevation)
    print(f"\nCamera: az={azimuth}, el={elevation}, dist={distance:.3f}")

    # 3. N-view levels
    n_levels = [n for n in [1, 2, 4, 8, 16] if n <= total_views]
    n_levels.append(total_views)
    # Deduplicate (if total_views is already in the list)
    n_levels = sorted(set(n_levels))
    print(f"N-view levels: {n_levels}")

    # Background color (must match render_surfel_cloud default)
    bg_color = (0.15, 0.15, 0.15)

    def measure_sharpness(img_uint8: np.ndarray) -> float:
        """Laplacian variance on foreground pixels only."""
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        # Foreground mask: pixels that differ from the background
        bg_gray = int(round(bg_color[0] * 255))
        fg_mask = gray != bg_gray
        if fg_mask.sum() == 0:
            return 0.0
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(np.var(lap[fg_mask]))

    # 4. Run trials
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    results = []  # (n_views, trial, sharpness)
    # Store one representative render per N-level for the combined figure
    representative_renders = {}

    for n in n_levels:
        trials = 1 if n == total_views else n_trials
        for trial in range(trials):
            # Select subset
            if n == total_views:
                subset_idx = list(range(total_views))
            else:
                subset_idx = rng.choice(total_views, size=n, replace=False).tolist()

            # Concatenate surfels from selected views
            pos_list = [clouds[i].canonical_pos for i in subset_idx]
            col_list = [clouds[i].color for i in subset_idx]
            pos = np.concatenate(pos_list, axis=0)
            col = np.concatenate(col_list, axis=0)

            pos_t = torch.from_numpy(pos).to(device)
            col_t = torch.from_numpy(col).to(device)

            # Convert linear RGB to sRGB for rendering
            col_srgb = linear_to_srgb(col_t).clamp(0, 1)

            if high_contrast:
                # Grayscale (luminance weights)
                gray = (
                    0.299 * col_srgb[:, 0]
                    + 0.587 * col_srgb[:, 1]
                    + 0.114 * col_srgb[:, 2]
                )
                # Hard sigmoid: pushes toward 0 or 1
                gray = torch.sigmoid((gray - gray.median()) * contrast_gain)
                col_srgb = gray.unsqueeze(1).expand(-1, 3)

            # Render
            rendered = render_surfel_cloud(
                pos_t,
                col_srgb,
                mvp,
                (resolution, resolution),
                bg_color=bg_color,
                point_size=point_size,
            )
            img_uint8 = (rendered.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)

            # Measure sharpness
            sharpness = measure_sharpness(img_uint8)
            results.append((n, trial, sharpness))
            print(f"  N={n:3d}, trial={trial}: sharpness={sharpness:.2f}")

            # Save individual render (first trial only)
            if trial == 0:
                label = f"N={n}"
                from PIL import Image, ImageDraw

                pil_img = Image.fromarray(img_uint8)
                draw = ImageDraw.Draw(pil_img)
                draw.text((6, 6), label, fill=(0, 0, 0))
                draw.text((5, 5), label, fill=(255, 255, 255))
                labeled = np.array(pil_img)

                save_render(labeled, output / f"{identity}_N{n}.png")
                representative_renders[n] = labeled

    # 5. Save CSV
    csv_path = output / f"{identity}_sharpness_data.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n_views", "trial", "sharpness"])
        for row in results:
            writer.writerow(row)
    print(f"\nSaved data: {csv_path}")

    # 6. Build combined figure
    n_panels = len(representative_renders)
    fig = plt.figure(figsize=(4 * n_panels, 8))

    # Top row: render panels
    for i, n in enumerate(n_levels):
        if n in representative_renders:
            ax = fig.add_subplot(2, n_panels, i + 1)
            ax.imshow(representative_renders[n])
            ax.set_title(f"N={n}", fontsize=10)
            ax.axis("off")

    # Bottom: sharpness plot with error bars
    ax_plot = fig.add_subplot(2, 1, 2)

    # Compute mean and std per N-level
    from collections import defaultdict

    by_n = defaultdict(list)
    for n, trial, sharpness in results:
        by_n[n].append(sharpness)

    ns = sorted(by_n.keys())
    means = [np.mean(by_n[n]) for n in ns]
    stds = [np.std(by_n[n]) for n in ns]

    ax_plot.errorbar(ns, means, yerr=stds, marker="o", capsize=5, linewidth=2)
    ax_plot.set_xlabel("Number of views", fontsize=12)
    ax_plot.set_ylabel("Sharpness (Laplacian variance, FG only)", fontsize=12)
    ax_plot.set_title(f"Sharpness vs. N-views — {identity}", fontsize=13)
    ax_plot.set_xticks(ns)
    ax_plot.set_xticklabels([str(n) for n in ns])
    ax_plot.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = output / f"{identity}_sharpness_vs_nviews.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {fig_path}")

    print("\nDone.")


if __name__ == "__main__":
    typer.run(main)
