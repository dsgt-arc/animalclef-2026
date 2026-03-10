"""Post-detection diagnostics: scale count validation and summary statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .lattice import load_lattice

# Expected biological range for Texas horned lizard belly scales
EXPECTED_MIN_SCALES = 50
EXPECTED_MAX_SCALES = 400


def summarize_detections(
    detection_dir: Path,
    expected_min: int = EXPECTED_MIN_SCALES,
    expected_max: int = EXPECTED_MAX_SCALES,
) -> dict:
    """Compute summary statistics over all detection JSONs.

    Returns dict with:
        counts: list of (image_id, n_scales, median_area) sorted by n_scales
        flagged_low: images with fewer than expected_min scales
        flagged_high: images with more than expected_max scales
        stats: aggregate statistics (mean, median, std, min, max)
    """
    json_paths = sorted(detection_dir.glob("*.json"))
    if not json_paths:
        return {"counts": [], "flagged_low": [], "flagged_high": [], "stats": {}}

    counts = []
    for path in json_paths:
        data = load_lattice(path)
        n = data["n_scales"]
        median_area = data.get("median_area", 0.0)
        counts.append((data["image_id"], n, median_area))

    counts.sort(key=lambda x: x[1])
    scale_counts = np.array([c[1] for c in counts])

    flagged_low = [(img_id, n, ma) for img_id, n, ma in counts if n < expected_min]
    flagged_high = [(img_id, n, ma) for img_id, n, ma in counts if n > expected_max]

    stats = {
        "n_images": len(counts),
        "mean": float(np.mean(scale_counts)),
        "median": float(np.median(scale_counts)),
        "std": float(np.std(scale_counts)),
        "min": int(np.min(scale_counts)),
        "max": int(np.max(scale_counts)),
        "p10": float(np.percentile(scale_counts, 10)),
        "p90": float(np.percentile(scale_counts, 90)),
        "in_range": int(
            np.sum((scale_counts >= expected_min) & (scale_counts <= expected_max))
        ),
    }

    return {
        "counts": counts,
        "flagged_low": flagged_low,
        "flagged_high": flagged_high,
        "stats": stats,
    }


def format_summary(summary: dict) -> str:
    """Format summary dict as human-readable text."""
    lines = []
    stats = summary["stats"]
    if not stats:
        return "No detection files found."

    lines.append(f"=== Scale Detection Summary ({stats['n_images']} images) ===")
    lines.append(
        f"  Scales per image: {stats['mean']:.0f} mean, {stats['median']:.0f} median, {stats['std']:.0f} std"
    )
    lines.append(f"  Range: [{stats['min']}, {stats['max']}]")
    lines.append(f"  10th/90th percentile: [{stats['p10']:.0f}, {stats['p90']:.0f}]")
    lines.append(
        f"  In expected range [{EXPECTED_MIN_SCALES}, {EXPECTED_MAX_SCALES}]: {stats['in_range']}/{stats['n_images']}"
    )

    if summary["flagged_low"]:
        lines.append(
            f"\n  ⚠ {len(summary['flagged_low'])} under-detected (< {EXPECTED_MIN_SCALES} scales):"
        )
        for img_id, n, ma in summary["flagged_low"][:10]:
            lines.append(f"    {img_id}: {n} scales (median area {ma:.0f})")
        if len(summary["flagged_low"]) > 10:
            lines.append(f"    ... and {len(summary['flagged_low']) - 10} more")

    if summary["flagged_high"]:
        lines.append(
            f"\n  ⚠ {len(summary['flagged_high'])} over-detected (> {EXPECTED_MAX_SCALES} scales):"
        )
        for img_id, n, ma in summary["flagged_high"][:10]:
            lines.append(f"    {img_id}: {n} scales (median area {ma:.0f})")
        if len(summary["flagged_high"]) > 10:
            lines.append(f"    ... and {len(summary['flagged_high']) - 10} more")

    return "\n".join(lines)
