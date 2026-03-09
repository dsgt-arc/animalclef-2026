"""Lattice overlay and debugging visualizations for scale detection."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from pathlib import Path

from .detect import ScaleDetection


# Colors for dark/light labels
_COLORS = {"dark": "#1a237e", "light": "#ffd600", "unknown": "#888888"}
_EDGE_COLOR = "#00bcd4"

# Target < 100KB per image: low DPI + JPEG quality
_SAVE_DPI = 72
_SAVE_KWARGS = {"dpi": _SAVE_DPI, "bbox_inches": "tight"}


def _save_fig(fig: plt.Figure, output_path: Path) -> None:
    """Save figure as compressed JPEG (or PNG if path says so)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() in (".jpg", ".jpeg"):
        fig.savefig(output_path, pil_kwargs={"quality": 70}, **_SAVE_KWARGS)
    else:
        # For PNG, use low DPI to keep size down
        fig.savefig(output_path, **_SAVE_KWARGS)
    plt.close(fig)


def draw_scale_overlay(
    image: np.ndarray,
    detections: list[ScaleDetection],
    output_path: Path | None = None,
) -> plt.Figure | None:
    """Draw detected scale centroids colored by dark/light label."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(image)

    if detections:
        for label_val in ("dark", "light", "unknown"):
            subset = [d for d in detections if d.label == label_val]
            if subset:
                xs = [d.cx for d in subset]
                ys = [d.cy for d in subset]
                sizes = [max(5, d.area * 0.15) for d in subset]
                ax.scatter(
                    xs,
                    ys,
                    c=_COLORS[label_val],
                    s=sizes,
                    alpha=0.8,
                    edgecolors="white",
                    linewidths=0.3,
                    label=label_val,
                )
        ax.legend(loc="upper right", fontsize=8)

    ax.set_title(f"Scale Detections ({len(detections)} scales)")
    ax.axis("off")
    fig.tight_layout()

    if output_path:
        _save_fig(fig, output_path)
        return None
    return fig


def draw_lattice_overlay(
    image: np.ndarray,
    detections: list[ScaleDetection],
    edges: list[tuple[int, int]],
    output_path: Path | None = None,
) -> plt.Figure | None:
    """Draw Delaunay edges between neighbors + colored scale centroids."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(image)

    # Draw edges using LineCollection for performance
    if edges:
        lines = [
            [(detections[i].cx, detections[i].cy), (detections[j].cx, detections[j].cy)]
            for i, j in edges
        ]
        lc = LineCollection(lines, colors=_EDGE_COLOR, linewidths=0.5, alpha=0.6)
        ax.add_collection(lc)

    # Draw centroids
    if detections:
        for label_val in ("dark", "light", "unknown"):
            subset = [d for d in detections if d.label == label_val]
            if subset:
                xs = [d.cx for d in subset]
                ys = [d.cy for d in subset]
                ax.scatter(
                    xs,
                    ys,
                    c=_COLORS[label_val],
                    s=30,
                    alpha=0.9,
                    edgecolors="white",
                    linewidths=0.5,
                    label=label_val,
                    zorder=5,
                )
        ax.legend(loc="upper right", fontsize=8)

    ax.set_title(f"Lattice ({len(detections)} scales, {len(edges)} edges)")
    ax.axis("off")
    fig.tight_layout()

    if output_path:
        _save_fig(fig, output_path)
        return None
    return fig


def draw_lattice_debug(
    image: np.ndarray,
    all_detections: list[ScaleDetection],
    filtered_detections: list[ScaleDetection],
    lattice_detections: list[ScaleDetection],
    lattice_edges: list[tuple[int, int]],
    output_path: Path | None = None,
) -> plt.Figure | None:
    """Debug grid showing pipeline stages: all regions → size-filtered → final lattice.

    This is the key debugging tool. It shows:
    1. Original image
    2. ALL watershed regions (before any filtering) — if a scale is missing here,
       the watershed parameters need tuning
    3. After median area filter — if a scale disappears here, the size bounds
       are wrong for this image
    4. Final lattice (largest connected component) with dark/light labels and edges —
       if a scale disappears here, the Delaunay filtering is too aggressive
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    # Panel 1: Original
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    # Panel 2: All watershed regions
    axes[0, 1].imshow(image)
    if all_detections:
        xs = [d.cx for d in all_detections]
        ys = [d.cy for d in all_detections]
        sizes = [max(3, d.area * 0.08) for d in all_detections]
        axes[0, 1].scatter(xs, ys, c="red", s=sizes, alpha=0.5, edgecolors="none")
    axes[0, 1].set_title(f"All Watershed Regions ({len(all_detections)})")
    axes[0, 1].axis("off")

    # Panel 3: After median area filter
    axes[1, 0].imshow(image)
    if filtered_detections:
        xs = [d.cx for d in filtered_detections]
        ys = [d.cy for d in filtered_detections]
        sizes = [max(5, d.area * 0.12) for d in filtered_detections]
        axes[1, 0].scatter(
            xs, ys, c="orange", s=sizes, alpha=0.7, edgecolors="white", linewidths=0.3
        )
    # Show rejected regions as gray x markers
    kept_set = set(id(d) for d in filtered_detections)
    rejected = [d for d in all_detections if id(d) not in kept_set]
    if rejected:
        rx = [d.cx for d in rejected]
        ry = [d.cy for d in rejected]
        axes[1, 0].scatter(rx, ry, c="gray", s=15, alpha=0.4, marker="x")
    axes[1, 0].set_title(
        f"Median Area Filter ({len(filtered_detections)} kept, {len(rejected)} rejected)"
    )
    axes[1, 0].axis("off")

    # Panel 4: Final lattice
    axes[1, 1].imshow(image)
    if lattice_edges:
        lines = [
            [
                (lattice_detections[i].cx, lattice_detections[i].cy),
                (lattice_detections[j].cx, lattice_detections[j].cy),
            ]
            for i, j in lattice_edges
        ]
        lc = LineCollection(lines, colors=_EDGE_COLOR, linewidths=0.8, alpha=0.6)
        axes[1, 1].add_collection(lc)
    if lattice_detections:
        for label_val in ("dark", "light", "unknown"):
            subset = [d for d in lattice_detections if d.label == label_val]
            if subset:
                xs = [d.cx for d in subset]
                ys = [d.cy for d in subset]
                axes[1, 1].scatter(
                    xs,
                    ys,
                    c=_COLORS[label_val],
                    s=40,
                    alpha=0.9,
                    edgecolors="white",
                    linewidths=0.5,
                    label=label_val,
                    zorder=5,
                )
        axes[1, 1].legend(loc="upper right", fontsize=8)
    axes[1, 1].set_title(
        f"Lattice ({len(lattice_detections)} scales, {len(lattice_edges)} edges)"
    )
    axes[1, 1].axis("off")

    fig.suptitle("Lattice Detection Pipeline Debug", fontsize=14, y=0.98)
    fig.tight_layout()

    if output_path:
        _save_fig(fig, output_path)
        return None
    return fig
