from __future__ import annotations

import numpy as np


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise ImportError(
            "matplotlib is required for plotting utilities. Install with `pip install matplotlib`."
        ) from exc
    return plt


def plot_cluster_size_hist(
    labels: np.ndarray,
    *,
    bins: int = 30,
    title: str = "Cluster Size Distribution",
):
    plt = _require_matplotlib()
    _, counts = np.unique(np.asarray(labels), return_counts=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(counts, bins=int(bins))
    ax.set_xlabel("Cluster Size")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_similarity_score_hist(
    scores: np.ndarray,
    *,
    bins: int = 50,
    title: str = "Similarity Score Distribution",
):
    plt = _require_matplotlib()
    vals = np.asarray(scores, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=int(bins))
    ax.set_xlabel("Score")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


__all__ = [
    "plot_cluster_size_hist",
    "plot_similarity_score_hist",
]
