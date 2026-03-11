#!/usr/bin/env python3
"""
Generate report tables and plots from experiment_results.csv.

Produces:
  results/plots/ari_by_experiment.png     — mean ARI per (species, experiment)
  results/plots/ari_vs_eps_<species>.png  — ARI vs eps_selected scatter per species
  results/summary_table.csv              — mean ± std ARI table (E9 summary)

Usage:
  python src/plot_results.py --results results/experiment_results.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPERIMENT_ORDER = ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]
EXPERIMENT_LABELS = {
    "E0": "Mega\nno-TTA",
    "E1": "Miew\nno-TTA",
    "E2": "Mega\nHflip",
    "E3": "Mega\nHflip+Vflip",
    "E4": "Mega\nTTA4",
    "E5": "Miew\nHflip",
    "E6": "Miew\nHflip+Vflip",
    "E7": "Miew\nTTA4",
    "E8": "Mixed\nBaseline",
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["experiment_id"] = df["experiment_id"].str.upper()
    return df


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["species", "experiment_id"])["ARI_val"]
        .agg(["mean", "std", "median", "count"])
        .reset_index()
    )
    agg["mean_std"] = agg.apply(
        lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1
    )
    pivot = agg.pivot(index="species", columns="experiment_id", values="mean_std")
    return pivot


def plot_ari_bar(df: pd.DataFrame, out_dir: Path):
    species_list = sorted(df["species"].unique())
    exp_list = [e for e in EXPERIMENT_ORDER if e in df["experiment_id"].unique()]

    fig, axes = plt.subplots(
        1, len(species_list),
        figsize=(4 * len(species_list), 5),
        sharey=False,
    )
    if len(species_list) == 1:
        axes = [axes]

    for ax, species in zip(axes, species_list):
        sub = df[df["species"] == species]
        means, stds, labels = [], [], []
        for exp in exp_list:
            esub = sub[sub["experiment_id"] == exp]["ARI_val"]
            if len(esub) == 0:
                continue
            means.append(esub.mean())
            stds.append(esub.std())
            labels.append(EXPERIMENT_LABELS.get(exp, exp))

        x = np.arange(len(means))
        colors = plt.cm.tab10(np.linspace(0, 1, len(means)))
        ax.bar(x, means, yerr=stds, color=colors, capsize=4, width=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(species, fontsize=10)
        ax.set_ylabel("ARI (mean ± std across folds)")
        ax.set_ylim(0, max(0.5, max(means) * 1.25))
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")

    fig.suptitle("Mean ARI by Experiment and Species", fontsize=12, y=1.02)
    fig.tight_layout()
    out_path = out_dir / "ari_by_experiment.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_ari_vs_eps(df: pd.DataFrame, out_dir: Path):
    species_list = sorted(df["species"].unique())
    exp_highlight = ["E0", "E1", "E4", "E7"]

    for species in species_list:
        sub = df[df["species"] == species]
        exps = [e for e in exp_highlight if e in sub["experiment_id"].unique()]
        if not exps:
            continue

        fig, ax = plt.subplots(figsize=(7, 4))
        for exp in exps:
            esub = sub[sub["experiment_id"] == exp].sort_values("eps_selected")
            if len(esub) < 2:
                continue
            ax.scatter(
                esub["eps_selected"], esub["ARI_val"],
                label=EXPERIMENT_LABELS.get(exp, exp),
                alpha=0.7, s=50,
            )

        ax.set_xlabel("eps* (selected by inner CV)")
        ax.set_ylabel("Outer-val ARI")
        ax.set_title(f"ARI vs eps — {species}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        out_path = out_dir / f"ari_vs_eps_{species}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=None, help="Path to a single experiment_results.csv")
    p.add_argument("--results-dir", default=None, help="Root results dir; merges all */experiment_results.csv")
    p.add_argument("--out-dir", default="results/plots")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.results_dir:
        # Merge all per-experiment CSVs
        root = Path(args.results_dir)
        csvs = sorted(root.glob("*/experiment_results.csv"))
        if not csvs:
            print(f"No experiment_results.csv found under {root}")
            return
        df = pd.concat([load(c) for c in csvs], ignore_index=True)
        print(f"Merged {len(csvs)} CSV(s): {[c.parent.name for c in csvs]}")
        summary_path = root / "summary_table.csv"
    elif args.results:
        results_path = Path(args.results)
        df = load(results_path)
        print(f"Loaded {len(df)} rows from {results_path}")
        summary_path = results_path.parent / "summary_table.csv"
    else:
        print("Provide --results or --results-dir")
        return

    # Summary table
    tbl = summary_table(df)
    tbl.to_csv(summary_path)
    print(f"Summary table → {summary_path}")
    print(tbl.to_string())

    # Plots
    plot_ari_bar(df, out_dir)
    plot_ari_vs_eps(df, out_dir)

    print("Done.")


if __name__ == "__main__":
    main()
