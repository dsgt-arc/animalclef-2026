"""Analysis functions for keypoint extraction results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _extract_scores(entry: dict) -> list[float]:
    """Extract scores from a keypoint entry, handling both JSON formats.

    Supports:
      - {"keypoints": [{"x": .., "y": .., "score": ..}, ...]}  (on-disk format)
      - {"keypoint_scores": [0.5, ...]}  (test fixture format)
    """
    if "keypoint_scores" in entry:
        return entry["keypoint_scores"]
    return [kp["score"] for kp in entry.get("keypoints", [])]


def _extract_xy(entry: dict) -> tuple[list[float], list[float]]:
    """Extract x, y coordinate lists from a keypoint entry.

    Supports:
      - {"keypoints": [{"x": .., "y": .., "score": ..}, ...]}  (on-disk format)
      - {"keypoints": [[x, y], ...]}  (test fixture format)
    """
    xs, ys = [], []
    for kp in entry.get("keypoints", []):
        if isinstance(kp, dict):
            xs.append(kp["x"])
            ys.append(kp["y"])
        else:
            xs.append(kp[0])
            ys.append(kp[1])
    return xs, ys


def load_all_keypoints(keypoints_dir: Path) -> dict[str, dict[str, list[dict]]]:
    """Load all keypoint JSON files into a nested dict.

    Args:
        keypoints_dir: Path to keypoints/ directory with structure
            {extractor}/{species}/*.json

    Returns:
        {extractor: {species: [keypoint_dict, ...]}}
    """
    data: dict[str, dict[str, list[dict]]] = {}
    for json_path in sorted(keypoints_dir.rglob("*.json")):
        # keypoints_dir / extractor / species / image_id.json
        parts = json_path.relative_to(keypoints_dir).parts
        if len(parts) < 3:
            continue
        extractor, species = parts[0], parts[1]
        with open(json_path) as f:
            entry = json.load(f)
        data.setdefault(extractor, {}).setdefault(species, []).append(entry)
    return data


def plot_score_distributions(
    data: dict[str, dict[str, list[dict]]], output_dir: Path
) -> Path:
    """Plot per-extractor score distributions with species overlaid.

    Args:
        data: Output of load_all_keypoints
        output_dir: Directory to save the plot

    Returns:
        Path to the saved plot
    """
    extractors = sorted(data.keys())
    all_species = sorted({sp for ext in data.values() for sp in ext})
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_species)))
    species_colors = dict(zip(all_species, colors))

    fig, axes = plt.subplots(1, len(extractors), figsize=(6 * len(extractors), 5))
    if len(extractors) == 1:
        axes = [axes]

    for ax, ext_name in zip(axes, extractors):
        for sp in all_species:
            entries = data.get(ext_name, {}).get(sp, [])
            scores = []
            for entry in entries:
                scores.extend(_extract_scores(entry))
            if scores:
                ax.hist(
                    scores,
                    bins=50,
                    alpha=0.5,
                    density=True,
                    label=sp,
                    color=species_colors[sp],
                )
        ax.set_title(ext_name, fontsize=12)
        ax.set_xlabel("Score")
        ax.set_ylabel("Density")
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8)

    fig.suptitle("Keypoint Score Distributions", fontsize=14)
    fig.tight_layout()

    out_path = output_dir / "analysis" / "score_distributions.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_threshold_sweep(
    data: dict[str, dict[str, list[dict]]],
    output_dir: Path,
    n_thresholds: int = 50,
) -> Path:
    """Plot surviving keypoint count vs threshold for each extractor.

    Args:
        data: Output of load_all_keypoints
        output_dir: Directory to save the plot
        n_thresholds: Number of threshold steps

    Returns:
        Path to the saved plot
    """
    extractors = sorted(data.keys())
    all_species = sorted({sp for ext in data.values() for sp in ext})
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_species)))
    species_colors = dict(zip(all_species, colors))

    fig, axes = plt.subplots(1, len(extractors), figsize=(6 * len(extractors), 5))
    if len(extractors) == 1:
        axes = [axes]

    for ax, ext_name in zip(axes, extractors):
        for sp in all_species:
            entries = data.get(ext_name, {}).get(sp, [])
            scores = []
            for entry in entries:
                scores.extend(_extract_scores(entry))
            if not scores:
                continue
            scores_arr = np.array(scores)
            thresholds = np.linspace(scores_arr.min(), scores_arr.max(), n_thresholds)
            counts = [(scores_arr >= t).sum() for t in thresholds]
            ax.plot(thresholds, counts, label=sp, color=species_colors[sp])
        ax.set_title(ext_name, fontsize=12)
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Surviving Keypoints")
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8)

    fig.suptitle("Threshold Sweep: Surviving Keypoints", fontsize=14)
    fig.tight_layout()

    out_path = output_dir / "analysis" / "threshold_sweep.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spatial_heatmaps(
    data: dict[str, dict[str, list[dict]]],
    output_dir: Path,
    n_bins: int = 32,
) -> Path:
    """Plot spatial heatmaps of keypoint locations per species x extractor.

    Args:
        data: Output of load_all_keypoints
        output_dir: Directory to save the plot
        n_bins: Number of bins for 2D histogram

    Returns:
        Path to the saved plot
    """
    extractors = sorted(data.keys())
    all_species = sorted({sp for ext in data.values() for sp in ext})

    n_rows = len(all_species)
    n_cols = len(extractors)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), squeeze=False
    )

    for row, sp in enumerate(all_species):
        for col, ext_name in enumerate(extractors):
            ax = axes[row, col]
            entries = data.get(ext_name, {}).get(sp, [])
            xs, ys = [], []
            for entry in entries:
                ex, ey = _extract_xy(entry)
                xs.extend(ex)
                ys.extend(ey)
            if xs:
                ax.hist2d(
                    xs,
                    ys,
                    bins=n_bins,
                    range=[[0, 512], [0, 512]],
                    cmap="hot",
                )
            ax.set_xlim(0, 512)
            ax.set_ylim(512, 0)  # image coordinates: y increases downward
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(ext_name, fontsize=11)
            if col == 0:
                ax.set_ylabel(sp, fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Spatial Keypoint Heatmaps", fontsize=14)
    fig.tight_layout()

    out_path = output_dir / "analysis" / "spatial_heatmaps.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
