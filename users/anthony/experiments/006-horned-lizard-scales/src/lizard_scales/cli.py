"""CLI for horned lizard scale detection: lizard-scales."""

from __future__ import annotations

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
from .diagnostics import format_summary, summarize_detections
from .visualize import draw_lattice_debug, draw_lattice_overlay, draw_scale_overlay

app = typer.Typer(help="Horned lizard scale detection for AnimalCLEF 2026")

DEFAULT_IMAGE_DIR = Path(
    "~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test"
)


def _load_mask(
    mask_dir: Path | None, image_id: str, shape: tuple[int, int]
) -> np.ndarray | None:
    """Load binary mask if mask_dir is provided and file exists."""
    if mask_dir is None:
        return None
    mask_path = mask_dir / f"{image_id}.png"
    if not mask_path.exists():
        return None
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    # Resize mask if it doesn't match image shape
    if mask.shape != shape:
        import cv2

        mask = cv2.resize(
            mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    return mask


def _process_image(
    image: np.ndarray,
    image_id: str,
    mask: np.ndarray | None,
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

    # Step 1: Tiled watershed (with optional mask)
    all_dets = detect_watershed_tiled(
        image,
        mask=mask,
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


@app.command("segment")
def segment(
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    output_dir: Path = typer.Option(
        Path("artifacts/masks"), help="Output directory for mask PNGs"
    ),
    device: str = typer.Option("auto", help="Device: auto, cuda, or cpu"),
    max_images: int | None = typer.Option(None, help="Limit images for smoke test"),
    model_id: str = typer.Option("facebook/sam2.1-hiera-small", help="SAM model ID"),
    detector_id: str = typer.Option(
        "IDEA-Research/grounding-dino-base", help="GroundingDINO model ID"
    ),
    overwrite: bool = typer.Option(False, help="Overwrite existing masks"),
    detection_threshold: float = typer.Option(
        0.1, help="GroundingDINO confidence threshold"
    ),
):
    """Run Grounded SAM segmentation (GroundingDINO + SAM2) to generate lizard masks."""
    from .segment import generate_masks

    image_dir = image_dir.expanduser()

    typer.echo(f"Segmenting images from {image_dir}")
    typer.echo(f"SAM: {model_id}, Detector: {detector_id}, Device: {device}")

    saved = generate_masks(
        image_dir=image_dir,
        output_dir=output_dir,
        model_id=model_id,
        detector_id=detector_id,
        device=device,
        max_images=max_images,
        overwrite=overwrite,
        detection_threshold=detection_threshold,
    )
    typer.echo(f"Saved {saved} masks to {output_dir}")


@app.command("detect")
def detect(
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    mask_dir: Path | None = typer.Option(
        None, help="Directory containing mask PNGs (from segment step)"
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
    """Run tiled watershed → lattice → classify → save JSON.

    If --mask-dir is provided, watershed is restricted to the masked region,
    which dramatically reduces false detections on background.
    """
    image_dir = image_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(image_dir.glob("*.jpg"))
    if max_images is not None:
        image_paths = image_paths[:max_images]

    mask_status = f"masks from {mask_dir}" if mask_dir else "no masks"
    typer.echo(
        f"Detecting scales on {len(image_paths)} images "
        f"(tile={tile_size}, overlap={tile_overlap}, {mask_status})"
    )

    for img_path in tqdm(image_paths, desc="Detecting"):
        image_id = img_path.stem
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = _load_mask(mask_dir, image_id, image.shape[:2])

        _, _, lattice_dets, lattice_edges = _process_image(
            image,
            image_id,
            mask,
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

    # Auto-run diagnostics
    summary = summarize_detections(output_dir)
    typer.echo(format_summary(summary))


@app.command("diagnose")
def diagnose(
    detection_dir: Path = typer.Option(
        Path("artifacts/detections"), help="Directory containing detection JSONs"
    ),
    expected_min: int = typer.Option(50, help="Minimum expected scale count"),
    expected_max: int = typer.Option(400, help="Maximum expected scale count"),
):
    """Print diagnostic summary of scale detection results."""
    summary = summarize_detections(
        detection_dir, expected_min=expected_min, expected_max=expected_max
    )
    typer.echo(format_summary(summary))


@app.command("visualize")
def visualize(
    image_dir: Path = typer.Option(
        DEFAULT_IMAGE_DIR, help="Directory containing lizard images"
    ),
    mask_dir: Path | None = typer.Option(
        None, help="Directory containing mask PNGs (for debug mode)"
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

    With --debug, also generates a 2x2 grid showing pipeline stages.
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
            mask = _load_mask(mask_dir, image_id, image.shape[:2])
            all_dets, filtered, lattice_dets, lattice_edges = _process_image(
                image,
                image_id,
                mask,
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
    segment_first: bool = typer.Option(
        False, help="Run SAM segmentation before detection"
    ),
    device: str = typer.Option("auto", help="Device for SAM segmentation"),
    debug: bool = typer.Option(True, help="Generate debug grids"),
    min_area: float = typer.Option(20.0, help="Minimum watershed region area"),
    max_area: float = typer.Option(5000.0, help="Maximum watershed region area"),
    min_distance: int = typer.Option(5, help="Min distance between watershed markers"),
    area_ratio_max: float = typer.Option(2.0, help="Max area ratio for Delaunay edges"),
    tile_size: int = typer.Option(512, help="Tile size for chunked watershed"),
    tile_overlap: int = typer.Option(64, help="Overlap between adjacent tiles"),
    max_images: int | None = typer.Option(None, help="Limit images"),
):
    """Run full pipeline: [segment →] detect → visualize."""
    image_dir = image_dir.expanduser()
    mask_dir = artifacts_dir / "masks"
    detection_dir = artifacts_dir / "detections"
    viz_dir = artifacts_dir / "visualizations"

    # Step 0: Segment (optional)
    if segment_first:
        typer.echo("=== Step 0: Segmentation ===")
        segment(
            image_dir=image_dir,
            output_dir=mask_dir,
            device=device,
            max_images=max_images,
        )
        use_masks = mask_dir
    else:
        # Use masks if they already exist
        use_masks = (
            mask_dir if mask_dir.exists() and any(mask_dir.glob("*.png")) else None
        )

    # Step 1: Detect
    typer.echo("\n=== Step 1: Detection ===")
    detect(
        image_dir=image_dir,
        mask_dir=use_masks,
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
        mask_dir=use_masks,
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
