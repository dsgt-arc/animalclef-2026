"""CLI for keypoint visualization: kpviz run."""

import json
import shutil
from pathlib import Path

import pandas as pd
import typer
from PIL import Image
from tqdm import tqdm

from .analyze import (
    load_all_keypoints,
    plot_score_distributions,
    plot_spatial_heatmaps,
    plot_threshold_sweep,
)
from .extract import EXTRACTORS, build_extractor, extract_keypoints, keypoints_to_json
from .select import select_images
from .visualize import draw_comparison_grid, draw_keypoints_overlay

app = typer.Typer(help="Keypoint feature visualization for AnimalCLEF species")

SPECIES_LIST = [
    "LynxID2025",
    "SalamanderID2025",
    "SeaTurtleID2022",
    "TexasHornedLizards",
]


@app.command("run")
def run(
    data_root: Path = typer.Option(..., help="Path to animal-clef-2026 data directory"),
    n_images: int = typer.Option(5, help="Number of images per species"),
    top_k: int | None = typer.Option(None, help="Show only top-k keypoints by score"),
    species: list[str] | None = typer.Option(
        None, help="Species to process (default: all)"
    ),
    extractors: str = typer.Option(
        "superpoint,aliked,sift", help="Comma-separated extractor names"
    ),
    output_dir: Path = typer.Option(
        Path("artifacts"), help="Output directory for artifacts"
    ),
    device: str = typer.Option("cpu", help="Device for extraction (cpu or cuda)"),
    seed: int = typer.Option(42, help="Random seed for image selection"),
):
    """Extract keypoints and generate visualizations for AnimalCLEF species."""
    metadata_path = data_root / "metadata.csv"
    if not metadata_path.exists():
        typer.echo(f"Error: metadata.csv not found at {metadata_path}")
        raise typer.Exit(1)

    metadata = pd.read_csv(metadata_path)
    species_list = species if species else SPECIES_LIST
    extractor_names = [e.strip() for e in extractors.split(",")]

    for ext in extractor_names:
        if ext not in EXTRACTORS:
            typer.echo(
                f"Error: unknown extractor '{ext}'. Choose from {list(EXTRACTORS)}"
            )
            raise typer.Exit(1)

    # Build extractors once up front
    extractor_instances = {
        name: build_extractor(name, device=device) for name in extractor_names
    }
    typer.echo(f"Loaded extractors: {', '.join(extractor_names)}")

    for sp in species_list:
        typer.echo(f"\n--- {sp} ---")
        selected = select_images(metadata, sp, n_images=n_images, seed=seed)
        typer.echo(f"Selected {len(selected)} images")

        for _, row in tqdm(list(selected.iterrows()), desc=sp):
            image_id = row["image_id"]
            image_path = data_root / row["path"]
            if not image_path.exists():
                typer.echo(f"  Warning: image not found: {image_path}")
                continue

            image = Image.open(image_path).convert("RGB")

            # Copy raw image (preserve original extension)
            raw_dir = output_dir / "images" / sp
            raw_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, raw_dir / f"{image_id}{image_path.suffix}")

            # Extract keypoints for each extractor
            extractor_results = {}
            for ext_name in extractor_names:
                result = extract_keypoints(
                    image,
                    ext_name,
                    device=device,
                    extractor=extractor_instances[ext_name],
                )
                extractor_results[ext_name] = result

                # Save JSON
                json_dir = output_dir / "keypoints" / ext_name / sp
                json_dir.mkdir(parents=True, exist_ok=True)
                json_data = keypoints_to_json(image_id, ext_name, result)
                with open(json_dir / f"{image_id}.json", "w") as f:
                    json.dump(json_data, f, indent=2)

                # Save overlay
                overlay_dir = output_dir / "overlays" / ext_name / sp
                overlay_path = overlay_dir / f"{image_id}.png"
                draw_keypoints_overlay(
                    image,
                    result["keypoints"],
                    result["keypoint_scores"],
                    extractor_name=ext_name,
                    top_k=top_k,
                    output_path=overlay_path,
                )

            # Save comparison grid
            comp_dir = output_dir / "comparisons" / sp
            comp_path = comp_dir / f"{image_id}.png"
            draw_comparison_grid(
                image,
                extractor_results,
                top_k=top_k,
                output_path=comp_path,
            )

        typer.echo(
            f"  Done: {len(selected)} images x {len(extractor_names)} extractors"
        )

    typer.echo(f"\nArtifacts saved to {output_dir.resolve()}")


@app.command("analyze")
def analyze(
    output_dir: Path = typer.Option(
        Path("artifacts"), help="Output directory containing keypoints/"
    ),
    n_bins: int = typer.Option(32, help="Number of bins for spatial heatmaps"),
    n_thresholds: int = typer.Option(50, help="Number of threshold steps for sweep"),
):
    """Analyze extracted keypoints and generate summary plots."""
    keypoints_dir = output_dir / "keypoints"
    if not keypoints_dir.exists():
        typer.echo(f"Error: keypoints directory not found at {keypoints_dir}")
        raise typer.Exit(1)

    typer.echo(f"Loading keypoints from {keypoints_dir}...")
    data = load_all_keypoints(keypoints_dir)

    n_extractors = len(data)
    n_total = sum(len(imgs) for ext in data.values() for imgs in ext.values())
    typer.echo(f"Loaded {n_total} keypoint files across {n_extractors} extractors")

    typer.echo("Plotting score distributions...")
    plot_score_distributions(data, output_dir)

    typer.echo("Plotting threshold sweep...")
    plot_threshold_sweep(data, output_dir, n_thresholds=n_thresholds)

    typer.echo("Plotting spatial heatmaps...")
    plot_spatial_heatmaps(data, output_dir, n_bins=n_bins)

    analysis_dir = output_dir / "analysis"
    typer.echo(f"\nAnalysis plots saved to {analysis_dir.resolve()}")


def main():
    app()
