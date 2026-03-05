"""CLI for horned lizard scale detection: lizard-scales."""

from pathlib import Path

import numpy as np
import typer
from PIL import Image
from tqdm import tqdm

from .detect import detect_watershed_tiled
from .lattice import (
    build_lattice,
    classify_dark_light,
    extract_largest_component,
    lattice_to_json,
    load_lattice,
    median_filter_detections,
    save_lattice,
)
from .visualize import draw_lattice_debug, draw_lattice_overlay, draw_scale_overlay

app = typer.Typer(help="Horned lizard scale detection for AnimalCLEF 2026")

DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
)


def _process_image(
    image: np.ndarray,
    image_id: str,
    min_area: float,
    max_area: float,
    min_distance: int,
    area_ratio_max: float,
    tile_size: int,
    tile_overlap: int,
) -> tuple[list, list, list, list]:
    """Run the full pipeline on one image, returning intermediate results for debugging.

    Returns:
        (all_detections, filtered_detections, lattice_detections, lattice_edges)
    """

    # Step 1: Tiled watershed
    all_dets = detect_watershed_tiled(
        image,
        tile_size=tile_size,
        overlap=tile_overlap,
        min_area=min_area,
        max_area=max_area,
        min_distance=min_distance,
    )

    # Step 2: Median area filter
    filtered = median_filter_detections(all_dets)

    # Step 3: Build lattice + extract largest component
    edges = build_lattice(filtered, area_ratio_max=area_ratio_max)
    lattice_dets, lattice_edges = extract_largest_component(filtered, edges)

    # Step 4: Classify dark/light
    classify_dark_light(image, lattice_dets)

    return all_dets, filtered, lattice_dets, lattice_edges


@app.command("detect")
def detect(
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    output_dir: Path = typer.Option(
        Path("artifacts/detections"), help="Output directory for detection JSONs"
    ),
    min_area: float = typer.Option(20.0, help="Minimum watershed region area"),
    max_area: float = typer.Option(5000.0, help="Maximum watershed region area"),
    min_distance: int = typer.Option(
        5, help="Minimum distance between watershed markers"
    ),
    area_ratio_max: float = typer.Option(
        2.0, help="Max area ratio for Delaunay edge filtering"
    ),
    tile_size: int = typer.Option(512, help="Tile size for chunked watershed"),
    tile_overlap: int = typer.Option(64, help="Overlap between adjacent tiles"),
    max_images: int | None = typer.Option(None, help="Limit images for smoke test"),
):
    """Run tiled watershed → lattice → classify → save JSON."""
    image_dir = image_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(image_dir.glob("*.jpg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]

    typer.echo(
        f"Detecting scales on {len(image_paths)} images "
        f"(tile={tile_size}, overlap={tile_overlap})"
    )

    for img_path in tqdm(image_paths, desc="Detecting"):
        image_id = img_path.stem
        image = np.array(Image.open(img_path).convert("RGB"))

        _, _, lattice_dets, lattice_edges = _process_image(
            image,
            image_id,
            min_area,
            max_area,
            min_distance,
            area_ratio_max,
            tile_size,
            tile_overlap,
        )

        data = lattice_to_json(image_id, lattice_dets, lattice_edges, image.shape[:2])
        save_lattice(output_dir / f"{image_id}.json", data)

    typer.echo(f"Saved {len(image_paths)} detection files to {output_dir}")


@app.command("visualize")
def visualize(
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    detection_dir: Path = typer.Option(
        Path("artifacts/detections"), help="Directory containing detection JSONs"
    ),
    output_dir: Path = typer.Option(
        Path("artifacts/visualizations"), help="Output directory for PNGs"
    ),
    debug: bool = typer.Option(
        False, help="Also generate debug grid (re-runs pipeline)"
    ),
    min_area: float = typer.Option(20.0, help="Watershed min area (for debug mode)"),
    max_area: float = typer.Option(5000.0, help="Watershed max area (for debug mode)"),
    min_distance: int = typer.Option(5, help="Watershed min distance (for debug mode)"),
    area_ratio_max: float = typer.Option(
        2.0, help="Delaunay area ratio max (for debug mode)"
    ),
    tile_size: int = typer.Option(
        512, help="Tile size (for debug mode, must match detect)"
    ),
    tile_overlap: int = typer.Option(
        64, help="Tile overlap (for debug mode, must match detect)"
    ),
    max_images: int | None = typer.Option(None, help="Limit images for smoke test"),
):
    """Generate overlay PNGs from detection JSONs.

    With --debug, also generates a 2x2 grid showing pipeline stages for
    diagnosing where scales are being lost.
    """
    from .detect import ScaleDetection

    image_dir = image_dir.expanduser()
    json_paths = sorted(detection_dir.glob("*.json"))
    if max_images is not None:
        json_paths = json_paths[:max_images]

    typer.echo(f"Visualizing {len(json_paths)} detection files")

    for json_path in tqdm(json_paths, desc="Visualizing"):
        data = load_lattice(json_path)
        image_id = data["image_id"]
        img_path = image_dir / f"{image_id}.jpg"
        if not img_path.exists():
            typer.echo(f"  Warning: image not found: {img_path}")
            continue

        image = np.array(Image.open(img_path).convert("RGB"))

        # Reconstruct detections from JSON
        detections = [
            ScaleDetection(
                cx=s["cx"],
                cy=s["cy"],
                area=s["area"],
                radius=s["radius"],
                label=s["label"],
            )
            for s in data["scales"]
        ]
        edges = [tuple(e) for e in data["edges"]]

        # Lattice overlay
        draw_lattice_overlay(
            image,
            detections,
            edges,
            output_path=output_dir / "lattice" / f"{image_id}.png",
        )

        # Scale overlay
        draw_scale_overlay(
            image,
            detections,
            output_path=output_dir / "scales" / f"{image_id}.png",
        )

        # Debug grid (re-runs pipeline to get intermediate results)
        if debug:
            all_dets, filtered, lattice_dets, lattice_edges = _process_image(
                image,
                image_id,
                min_area,
                max_area,
                min_distance,
                area_ratio_max,
                tile_size,
                tile_overlap,
            )
            draw_lattice_debug(
                image,
                all_dets,
                filtered,
                lattice_dets,
                lattice_edges,
                output_path=output_dir / "debug" / f"{image_id}.png",
            )

    typer.echo(f"Visualizations saved to {output_dir}")


@app.command("run")
def run(
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    artifacts_dir: Path = typer.Option(
        Path("artifacts"), help="Root artifacts directory"
    ),
    debug: bool = typer.Option(True, help="Generate debug grids"),
    min_area: float = typer.Option(20.0, help="Minimum watershed region area"),
    max_area: float = typer.Option(5000.0, help="Maximum watershed region area"),
    min_distance: int = typer.Option(5, help="Min distance between watershed markers"),
    area_ratio_max: float = typer.Option(2.0, help="Max area ratio for Delaunay edges"),
    tile_size: int = typer.Option(512, help="Tile size for chunked watershed"),
    tile_overlap: int = typer.Option(64, help="Overlap between adjacent tiles"),
    max_images: int | None = typer.Option(None, help="Limit images"),
):
    """Run full pipeline: detect → visualize (with debug grids by default)."""
    image_dir = image_dir.expanduser()
    detection_dir = artifacts_dir / "detections"
    viz_dir = artifacts_dir / "visualizations"

    # Step 1: Detect
    typer.echo("=== Step 1: Detection ===")
    detect(
        image_dir=image_dir,
        output_dir=detection_dir,
        min_area=min_area,
        max_area=max_area,
        min_distance=min_distance,
        area_ratio_max=area_ratio_max,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        max_images=max_images,
    )

    # Step 2: Visualize
    typer.echo("\n=== Step 2: Visualization ===")
    visualize(
        image_dir=image_dir,
        detection_dir=detection_dir,
        output_dir=viz_dir,
        debug=debug,
        min_area=min_area,
        max_area=max_area,
        min_distance=min_distance,
        area_ratio_max=area_ratio_max,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        max_images=max_images,
    )

    typer.echo(f"\nDone! All artifacts in {artifacts_dir.resolve()}")


def main():
    app()
