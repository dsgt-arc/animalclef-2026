"""Profile image resolution distributions across AnimalCLEF 2026 datasets.

Reads metadata.csv, opens each image with PIL (header only), and outputs:
- resolution_stats.csv: per-image dimensions
- histogram_{dataset}.png: resolution distribution per dataset
- summary.md: counts per resolution bucket per dataset
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from PIL import Image
from tqdm import tqdm

THRESHOLDS = [64, 128, 256]
DATASETS = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards"]


def profile(data_root: Path, output_dir: Path) -> pd.DataFrame:
    """Read all image dimensions and return a DataFrame."""
    meta = pd.read_csv(data_root / "metadata.csv")
    rows = []
    errors = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Reading image sizes"):
        img_path = data_root / row["path"]
        try:
            with Image.open(img_path) as img:
                w, h = img.size
            rows.append(
                {
                    "image_id": row["image_id"],
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "width": w,
                    "height": h,
                    "shorter_side": min(w, h),
                }
            )
        except Exception as e:
            errors.append(
                {"image_id": row["image_id"], "path": str(img_path), "error": str(e)}
            )

    if errors:
        print(f"\nWarning: {len(errors)} images could not be read:")
        for err in errors[:10]:
            print(f"  {err['path']}: {err['error']}")

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "resolution_stats.csv", index=False)
    print(f"Saved {len(df)} rows to {output_dir / 'resolution_stats.csv'}")
    return df


def make_histograms(df: pd.DataFrame, output_dir: Path):
    """Generate per-dataset resolution histograms."""
    for dataset in DATASETS:
        subset = df[df["dataset"] == dataset]
        if subset.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{dataset} — Resolution Distribution (n={len(subset)})")

        for ax, (col, label) in zip(
            axes,
            [
                ("shorter_side", "Shorter side (px)"),
                ("shorter_side", "Shorter side (px) — log"),
            ],
        ):
            vals = subset[col]
            ax.hist(vals, bins=80, edgecolor="black", alpha=0.7)
            for t in THRESHOLDS:
                ax.axvline(t, color="red", linestyle="--", alpha=0.6, label=f"{t}px")
            ax.set_xlabel(label)
            ax.set_ylabel("Count")
            ax.legend()

        # Second plot with log x-axis for better visibility of small images
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Shorter side (px) — log scale")

        plt.tight_layout()
        fig.savefig(output_dir / f"histogram_{dataset}.png", dpi=150)
        plt.close(fig)
        print(f"Saved histogram for {dataset}")


def make_summary(df: pd.DataFrame, output_dir: Path):
    """Generate summary.md with counts per bucket per dataset."""
    lines = ["# Resolution Profile Summary\n"]

    # Overall stats
    lines.append(f"**Total images profiled**: {len(df)}\n")

    # Per-dataset table
    lines.append("## Per-Dataset Resolution Buckets\n")
    lines.append(
        "| Dataset | Split | Total | <64px | <128px | <256px | 256px+ | Median | Min | Max |"
    )
    lines.append(
        "|---------|-------|------:|------:|-------:|-------:|-------:|-------:|----:|----:|"
    )

    for dataset in DATASETS:
        for split in ["train", "test"]:
            subset = df[(df["dataset"] == dataset) & (df["split"] == split)]
            if subset.empty:
                continue
            s = subset["shorter_side"]
            n = len(s)
            row = (
                f"| {dataset} | {split} | {n} "
                f"| {(s < 64).sum()} ({(s < 64).mean() * 100:.1f}%) "
                f"| {(s < 128).sum()} ({(s < 128).mean() * 100:.1f}%) "
                f"| {(s < 256).sum()} ({(s < 256).mean() * 100:.1f}%) "
                f"| {(s >= 256).sum()} ({(s >= 256).mean() * 100:.1f}%) "
                f"| {s.median():.0f} | {s.min()} | {s.max()} |"
            )
            lines.append(row)

    # Decision gate
    test_df = df[df["split"] == "test"]
    if len(test_df) > 0:
        pct_sub128 = (test_df["shorter_side"] < 128).mean() * 100
        lines.append("\n## Decision Gate\n")
        lines.append(f"**Test images with shorter side < 128px**: {pct_sub128:.1f}%\n")
        if pct_sub128 < 5:
            lines.append(
                "> **Recommendation**: <5% of test images are sub-128px. "
                "SR preprocessing is unlikely to move ARI meaningfully. "
                "Consider stopping here or focusing only on the affected dataset."
            )
        else:
            lines.append(
                f"> **Recommendation**: {pct_sub128:.1f}% of test images are sub-128px. "
                "Proceeding to Phase 2 (SR + evaluation) is warranted."
            )

    summary_path = output_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"Saved summary to {summary_path}")


def main(
    data_root: Path = typer.Argument(..., help="Path to animal-clef-2026 data root"),
    output_dir: Path = typer.Option(
        "artifacts/resolution-profile", help="Output directory"
    ),
):
    """Profile image resolution distributions for all AnimalCLEF datasets."""
    print(f"Data root: {data_root}")
    print(f"Output dir: {output_dir}")

    df = profile(data_root, output_dir)
    make_histograms(df, output_dir)
    make_summary(df, output_dir)

    print(
        "\nDone! Review artifacts/resolution-profile/summary.md for the decision gate."
    )


if __name__ == "__main__":
    typer.run(main)
