"""Overlay drawing and comparison grid generation."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from PIL import Image


def draw_keypoints_overlay(
    image: Image.Image,
    keypoints: np.ndarray,
    scores: np.ndarray,
    extractor_name: str,
    top_k: int | None = None,
    output_path: Path | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure | None:
    """Draw keypoints on an image with confidence-colored markers.

    Args:
        image: PIL image (will be resized to 512x512 for consistency)
        keypoints: (N, 2) array of (x, y) coordinates in 512x512 space
        scores: (N,) array of confidence scores
        extractor_name: Name for the title
        top_k: If set, only show the top_k highest-scoring keypoints
        output_path: If set, save the figure to this path
        ax: If provided, draw on this axes instead of creating a new figure

    Returns:
        Figure if ax was None, else None
    """
    image_resized = image.resize((512, 512))

    kp = keypoints.copy()
    sc = scores.copy()

    # Select top-k by score
    if top_k is not None and len(sc) > top_k:
        idx = np.argsort(sc)[-top_k:]
        kp = kp[idx]
        sc = sc[idx]

    # Normalize scores to [0, 1] for colormap
    if len(sc) > 0:
        sc_min, sc_max = sc.min(), sc.max()
        if sc_max > sc_min:
            sc_norm = (sc - sc_min) / (sc_max - sc_min)
        else:
            sc_norm = np.ones_like(sc)
    else:
        sc_norm = np.array([])

    # Size proportional to confidence
    sizes = 5 + 45 * sc_norm if len(sc_norm) > 0 else np.array([])

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    else:
        fig = None

    ax.imshow(image_resized)
    if len(kp) > 0:
        ax.scatter(
            kp[:, 0],
            kp[:, 1],
            c="red",
            s=sizes,
            alpha=0.8,
            edgecolors="darkred",
            linewidths=0.3,
        )

    n_display = len(kp)
    ax.set_title(f"{extractor_name} ({n_display} kp)", fontsize=10)
    ax.axis("off")

    if own_fig:
        fig.tight_layout()
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            return None
        return fig

    return None


def draw_comparison_grid(
    image: Image.Image,
    extractor_results: dict[str, dict],
    top_k: int | None = None,
    output_path: Path | None = None,
) -> plt.Figure | None:
    """Draw a comparison grid: Original + one panel per extractor.

    Uses 2x2 layout when there are 4 panels (1 original + 3 extractors),
    otherwise falls back to a single-row layout.

    Args:
        image: PIL image
        extractor_results: {extractor_name: extract_keypoints() result}
        top_k: If set, only show top_k keypoints per extractor
        output_path: If set, save to this path

    Returns:
        The matplotlib Figure
    """
    n_panels = 1 + len(extractor_results)
    if n_panels == 4:
        fig, axes_2d = plt.subplots(2, 2, figsize=(10, 10))
        axes = axes_2d.flatten()
    else:
        fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
        if n_panels == 1:
            axes = [axes]

    # Original image
    axes[0].imshow(image.resize((512, 512)))
    axes[0].set_title("Original", fontsize=10)
    axes[0].axis("off")

    # Extractor overlays
    for i, (name, result) in enumerate(extractor_results.items(), start=1):
        draw_keypoints_overlay(
            image,
            result["keypoints"],
            result["keypoint_scores"],
            extractor_name=name,
            top_k=top_k,
            ax=axes[i],
        )

    fig.tight_layout()
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None

    return fig
