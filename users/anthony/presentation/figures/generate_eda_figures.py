"""Generate EDA figures for AnimalCLEF 2026 progress presentation."""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path

DATA_ROOT = Path.home() / "scratch/animalclef-2026/data/animal-clef-2026"
METADATA = DATA_ROOT / "metadata.csv"
OUT_DIR = Path(__file__).parent

DATASETS = {
    "LynxID2025": "Lynx",
    "SalamanderID2025": "Salamander",
    "SeaTurtleID2022": "Sea Turtle",
    "TexasHornedLizards": "Horned Lizard",
}


def load_metadata():
    df = pd.read_csv(METADATA)
    return df


def generate_sample_grid(df):
    """2x2 grid of sample images, one per species."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    # Per-species seeds chosen to show clear, representative samples
    seeds = {
        "LynxID2025": 10,
        "SalamanderID2025": 42,
        "SeaTurtleID2022": 42,
        "TexasHornedLizards": 42,
    }

    for ax, (dataset, label) in zip(axes, DATASETS.items()):
        sub = df[df["dataset"] == dataset]
        # prefer train, fallback to test
        train = sub[sub["split"] == "train"]
        sample = train if len(train) > 0 else sub
        row = sample.sample(1, random_state=seeds[dataset]).iloc[0]
        img_path = DATA_ROOT / row["path"]
        img = mpimg.imread(str(img_path))
        ax.imshow(img)
        ax.set_title(label, fontsize=14, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(pad=1.0)
    plt.savefig(OUT_DIR / "sample_images.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved sample_images.png")


def generate_identity_distribution(df):
    """4 subplots: histogram of images-per-identity for each species."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.flatten()

    for ax, (dataset, label) in zip(axes, DATASETS.items()):
        train = df[(df["dataset"] == dataset) & (df["split"] == "train")]
        if len(train) == 0 or train["identity"].isna().all():
            ax.text(
                0.5,
                0.5,
                "Discovery only\n(no training data)",
                ha="center",
                va="center",
                fontsize=14,
                transform=ax.transAxes,
                color="gray",
            )
            ax.set_title(label, fontsize=13, fontweight="bold")
            ax.set_xlabel("Images per identity")
            ax.set_ylabel("Count")
            continue

        counts = train.groupby("identity").size()
        ax.hist(counts, bins=30, color="#4C72B0", edgecolor="white", linewidth=0.5)
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlabel("Images per identity")
        ax.set_ylabel("Count")

        # annotate stats
        med = int(counts.median())
        ax.axvline(med, color="red", linestyle="--", linewidth=1.2)
        ax.text(
            0.95,
            0.90,
            f"n={len(counts)} IDs\nmedian={med}\nmax={counts.max()}",
            ha="right",
            va="top",
            fontsize=9,
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
        )

    plt.tight_layout(pad=1.5)
    plt.savefig(OUT_DIR / "identity_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved identity_distribution.png")


def generate_ari_progression():
    """Bar chart of ARI progression across submissions."""
    labels = [
        "v1\nHDBSCAN\nB=20",
        "v1+Louvain\n(lizards)",
        "v2\nLouvain\nB=n_test",
        "Baseline\n(starter)",
        "Top\nscore",
    ]
    values = [0.113, 0.126, 0.206, 0.194, 0.307]
    colors = ["#7A9CC6", "#7A9CC6", "#2C6FAC", "#D4D4D4", "#D4D4D4"]
    edgecolors = ["none", "none", "none", "#888", "#888"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(
        labels, values, color=colors, edgecolor=edgecolors, linewidth=1.5, width=0.6
    )

    # add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_ylabel("Adjusted Rand Index (ARI)", fontsize=12)
    ax.set_ylim(0, 0.38)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # legend annotation
    ax.annotate(
        "Ours",
        xy=(2, 0.206),
        xytext=(2.8, 0.27),
        arrowprops=dict(arrowstyle="->", color="#2C6FAC"),
        fontsize=11,
        color="#2C6FAC",
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "ari_progression.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved ari_progression.png")


if __name__ == "__main__":
    df = load_metadata()
    generate_sample_grid(df)
    generate_identity_distribution(df)
    generate_ari_progression()
    print("All figures generated.")
