#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from matplotlib.patches import FancyBboxPatch
import pandas as pd
import yaml


LABELED_DATASETS = ("LynxID2025", "SalamanderID2025", "SeaTurtleID2022")
ALL_DATASETS = (*LABELED_DATASETS, "TexasHornedLizards")


@dataclass
class DatasetRow:
    dataset: str
    ari: float | None
    pairwise_recall: float | None
    alpha: float | None
    threshold: float | None
    n_test: int | None
    n_clusters: int | None
    n_singletons: int | None
    test_knn_pairs: int | None
    test_local_pairs: int | None
    mean_degree: float | None
    retrieval_k: int | None
    retrieval_b: int | None
    retrieval_mutual: bool | None
    fusion_method: str | None
    weights: dict[str, float]


@dataclass
class RunRow:
    experiment_group: str
    run_key: str
    run_dir: Path
    full_four_datasets: bool
    macro_ari_labeled: float | None
    datasets: dict[str, DatasetRow]
    salamander_components: int | None
    salamander_largest_component: int | None


def _float_or_none(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _int_or_none(v) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _cluster_stats(path: Path) -> tuple[int | None, int | None]:
    if not path.exists():
        return None, None
    counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("cluster")
            if label is not None:
                counts[str(label)] += 1
    if not counts:
        return 0, 0
    return len(counts), sum(1 for v in counts.values() if v == 1)


def _mutual_or_direct_pairs(knn_idx: np.ndarray, mutual: bool) -> list[tuple[int, int]]:
    n, _ = knn_idx.shape
    pair_set: set[tuple[int, int]] = set()
    if mutual:
        neigh = [set(knn_idx[i].tolist()) for i in range(n)]
        for i in range(n):
            for j in knn_idx[i]:
                jj = int(j)
                if i == jj:
                    continue
                if i not in neigh[jj]:
                    continue
                a, b = (i, jj) if i < jj else (jj, i)
                pair_set.add((a, b))
    else:
        for i in range(n):
            for j in knn_idx[i]:
                jj = int(j)
                if i == jj:
                    continue
                a, b = (i, jj) if i < jj else (jj, i)
                pair_set.add((a, b))
    return sorted(pair_set)


def _connectivity_components(run_dir: Path, mutual: bool) -> tuple[int | None, int | None]:
    idx_path = run_dir / "SalamanderID2025" / "test_knn_indices.npy"
    if not idx_path.exists():
        return None, None
    knn_idx = np.load(idx_path)
    n = int(knn_idx.shape[0])
    pairs = _mutual_or_direct_pairs(knn_idx, mutual=mutual)
    if not pairs:
        return n, 1
    arr = np.array(pairs, dtype=np.int32)
    rows = np.concatenate([arr[:, 0], arr[:, 1]])
    cols = np.concatenate([arr[:, 1], arr[:, 0]])
    data = np.ones(rows.shape[0], dtype=np.int8)
    graph = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    n_components, labels = connected_components(graph, directed=False)
    largest = int(np.bincount(labels).max()) if labels.size else 0
    return int(n_components), largest


def load_runs(project_root: Path) -> list[RunRow]:
    root = project_root / "experiments" / "all"
    rows: list[RunRow] = []
    for exp_dir in sorted(d for d in root.iterdir() if d.is_dir() and d.name[:3].isdigit()):
        artifacts = exp_dir / "artifacts"
        if not artifacts.exists():
            continue
        for run_dir in sorted(d for d in artifacts.iterdir() if d.is_dir()):
            summary_path = run_dir / "summary.json"
            if not summary_path.exists():
                continue
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue

            ds_rows: dict[str, DatasetRow] = {}
            ari_values: list[float] = []
            for ds_name in ALL_DATASETS:
                ds = summary.get(ds_name)
                if not isinstance(ds, dict):
                    continue
                val = ds.get("val", {}) if isinstance(ds.get("val"), dict) else {}
                pair_counts = ds.get("pair_counts", {}) if isinstance(ds.get("pair_counts"), dict) else {}
                graph = ds.get("graph", {}) if isinstance(ds.get("graph"), dict) else {}
                retrieval = ds.get("retrieval", {}) if isinstance(ds.get("retrieval"), dict) else {}
                weights = ds.get("weights", {}) if isinstance(ds.get("weights"), dict) else {}

                n_clusters, n_singletons = _cluster_stats(run_dir / ds_name / "clusters.csv")
                ari = _float_or_none(val.get("ari_selected"))
                if ds_name in LABELED_DATASETS and ari is not None:
                    ari_values.append(ari)
                ds_rows[ds_name] = DatasetRow(
                    dataset=ds_name,
                    ari=ari,
                    pairwise_recall=_float_or_none(val.get("pairwise_recall")),
                    alpha=_float_or_none(ds.get("alpha")),
                    threshold=_float_or_none(ds.get("agglo_threshold")),
                    n_test=_int_or_none(ds.get("n_test")),
                    n_clusters=n_clusters,
                    n_singletons=n_singletons,
                    test_knn_pairs=_int_or_none(pair_counts.get("test_knn_pairs")),
                    test_local_pairs=_int_or_none(pair_counts.get("test_local_pairs")),
                    mean_degree=_float_or_none(graph.get("mean_degree")),
                    retrieval_k=_int_or_none(retrieval.get("k")),
                    retrieval_b=_int_or_none(retrieval.get("b_local")),
                    retrieval_mutual=bool(retrieval.get("mutual_knn")) if "mutual_knn" in retrieval else None,
                    fusion_method=str(ds.get("fusion_method")) if ds.get("fusion_method") is not None else None,
                    weights={str(k): float(v) for k, v in weights.items()},
                )

            full = all(ds in ds_rows for ds in ALL_DATASETS)
            macro = float(np.mean(ari_values)) if ari_values else None
            mutual = True
            if "SalamanderID2025" in ds_rows and ds_rows["SalamanderID2025"].retrieval_mutual is not None:
                mutual = bool(ds_rows["SalamanderID2025"].retrieval_mutual)
            n_comp, largest = _connectivity_components(run_dir, mutual=mutual)

            rows.append(
                RunRow(
                    experiment_group=exp_dir.name,
                    run_key=run_dir.name,
                    run_dir=run_dir,
                    full_four_datasets=full,
                    macro_ari_labeled=macro,
                    datasets=ds_rows,
                    salamander_components=n_comp,
                    salamander_largest_component=largest,
                )
            )
    return rows


def write_tables(out_dir: Path, runs: list[RunRow]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    ranking = [r for r in runs if r.full_four_datasets and r.macro_ari_labeled is not None]
    ranking.sort(key=lambda r: float(r.macro_ari_labeled), reverse=True)

    with (out_dir / "full_run_ranking.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "experiment_group",
                "run_key",
                "macro_ari_labeled",
                "lynx_ari",
                "salamander_ari",
                "seaturtle_ari",
                "texas_ari",
            ]
        )
        for i, r in enumerate(ranking, start=1):
            writer.writerow(
                [
                    i,
                    r.experiment_group,
                    r.run_key,
                    f"{r.macro_ari_labeled:.6f}",
                    f"{r.datasets['LynxID2025'].ari:.6f}" if r.datasets["LynxID2025"].ari is not None else "",
                    (
                        f"{r.datasets['SalamanderID2025'].ari:.6f}"
                        if r.datasets["SalamanderID2025"].ari is not None
                        else ""
                    ),
                    (
                        f"{r.datasets['SeaTurtleID2022'].ari:.6f}"
                        if r.datasets["SeaTurtleID2022"].ari is not None
                        else ""
                    ),
                    (
                        f"{r.datasets['TexasHornedLizards'].ari:.6f}"
                        if r.datasets["TexasHornedLizards"].ari is not None
                        else ""
                    ),
                ]
            )

    with (out_dir / "salamander_diagnostics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "experiment_group",
                "run_key",
                "salamander_ari",
                "n_clusters",
                "n_singletons",
                "singleton_ratio",
                "pairwise_recall",
                "retrieval_k",
                "retrieval_b",
                "test_knn_pairs",
                "test_local_pairs",
                "mean_degree",
                "graph_components",
                "largest_component",
            ]
        )
        for r in ranking:
            sal = r.datasets["SalamanderID2025"]
            ratio = (
                (sal.n_singletons / sal.n_test)
                if (sal.n_singletons is not None and sal.n_test not in (None, 0))
                else None
            )
            writer.writerow(
                [
                    r.experiment_group,
                    r.run_key,
                    f"{sal.ari:.6f}" if sal.ari is not None else "",
                    sal.n_clusters if sal.n_clusters is not None else "",
                    sal.n_singletons if sal.n_singletons is not None else "",
                    f"{ratio:.6f}" if ratio is not None else "",
                    f"{sal.pairwise_recall:.6f}" if sal.pairwise_recall is not None else "",
                    sal.retrieval_k if sal.retrieval_k is not None else "",
                    sal.retrieval_b if sal.retrieval_b is not None else "",
                    sal.test_knn_pairs if sal.test_knn_pairs is not None else "",
                    sal.test_local_pairs if sal.test_local_pairs is not None else "",
                    f"{sal.mean_degree:.6f}" if sal.mean_degree is not None else "",
                    r.salamander_components if r.salamander_components is not None else "",
                    r.salamander_largest_component if r.salamander_largest_component is not None else "",
                ]
            )

    with (out_dir / "kaggle_leaderboard_snapshot_2026-02-23.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["team_name", "public_score"])
        for team, score in LEADERBOARD_2026_02_23:
            writer.writerow([team, score])


def write_dataset_identity_stats(project_root: Path, out_dir: Path) -> None:
    cfg_path = project_root / "experiments" / "kaggle-submission-best-b300" / "config.yaml"
    if not cfg_path.exists():
        return
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    root_dir = str((cfg.get("data") or {}).get("root_dir") or "").strip()
    if not root_dir:
        return
    meta_path = Path(root_dir).expanduser() / "metadata.csv"
    if not meta_path.exists():
        return

    meta = pd.read_csv(meta_path)
    train = meta[meta["split"] == "train"].dropna(subset=["identity"]).copy()

    with (out_dir / "dataset_train_identity_stats.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "n_train_images",
                "n_unique_identities",
                "mean_images_per_identity",
                "median_images_per_identity",
                "singleton_identities",
                "singleton_identity_ratio",
            ]
        )
        for ds_name, grp in train.groupby("dataset"):
            counts = grp["identity"].astype(str).value_counts()
            writer.writerow(
                [
                    ds_name,
                    int(len(grp)),
                    int(counts.size),
                    float(counts.mean()),
                    float(counts.median()),
                    int((counts == 1).sum()),
                    float((counts == 1).mean()),
                ]
            )


def _run_label(r: RunRow) -> str:
    return f"{r.experiment_group[:3]}/{r.run_key}"


def fig_overall_ranking(fig_dir: Path, runs: list[RunRow]) -> None:
    ranking = [r for r in runs if r.full_four_datasets and r.macro_ari_labeled is not None]
    ranking.sort(key=lambda r: float(r.macro_ari_labeled), reverse=True)
    top = ranking[:12]
    labels = [_run_label(r) for r in reversed(top)]
    values = [float(r.macro_ari_labeled) for r in reversed(top)]
    colors = ["#2d6a4f" if r.run_key == "b300" and r.experiment_group.startswith("003-") else "#577590" for r in reversed(top)]

    plt.figure(figsize=(10, 6))
    bars = plt.barh(labels, values, color=colors, edgecolor="black", linewidth=0.4)
    for bar, v in zip(bars, values):
        plt.text(v + 0.002, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    plt.xlabel("Macro Validation ARI (Lynx + Salamander + SeaTurtle)")
    plt.title("Top Completed Full-Dataset Runs in experiments/all")
    plt.xlim(0.25, max(values) + 0.03)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig01_overall_ranking_macro_ari.png", dpi=220)
    plt.close()


def fig_pipeline_overview(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.axis("off")

    boxes = [
        (0.02, 0.20, 0.17, 0.60, "#577590", "Images\nby dataset"),
        (0.22, 0.20, 0.18, 0.60, "#4d908e", "Global embedding\n(MiewID) + KNN"),
        (0.43, 0.20, 0.21, 0.60, "#43aa8b", "Local matching\n(wildlife-tools + Kornia)"),
        (0.67, 0.20, 0.15, 0.60, "#90be6d", "Isotonic\ncalibration"),
        (0.84, 0.20, 0.14, 0.60, "#f9c74f", "Weighted fusion\n+ Agglo clustering"),
    ]

    for x, y, w, h, color, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            linewidth=1.0,
            edgecolor="black",
            facecolor=color,
            alpha=0.95,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=10,
            color="white" if color != "#f9c74f" else "black",
            fontweight="bold",
        )

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        y1 = boxes[i][1] + boxes[i][3] / 2
        x2 = boxes[i + 1][0]
        y2 = boxes[i + 1][1] + boxes[i + 1][3] / 2
        ax.annotate(
            "",
            xy=(x2 - 0.008, y2),
            xytext=(x1 + 0.008, y1),
            arrowprops=dict(arrowstyle="->", lw=2.0, color="#333333"),
        )

    ax.set_title("Pipeline Overview Used in experiments/all and Kaggle Submission", fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig00_pipeline_overview.png", dpi=220)
    plt.close()


def fig_salamander_fragmentation(fig_dir: Path, runs: list[RunRow]) -> None:
    ranking = [r for r in runs if r.full_four_datasets and r.macro_ari_labeled is not None]
    xs = []
    ys = []
    labels = []
    bs = []
    for r in ranking:
        sal = r.datasets["SalamanderID2025"]
        if sal.ari is None or sal.n_singletons is None or sal.n_test in (None, 0):
            continue
        xs.append(sal.n_singletons / sal.n_test)
        ys.append(sal.ari)
        labels.append(_run_label(r))
        bs.append(sal.retrieval_b if sal.retrieval_b is not None else 0)

    plt.figure(figsize=(9, 6))
    sc = plt.scatter(xs, ys, c=bs, cmap="viridis", s=55, edgecolors="black", linewidths=0.4)
    cbar = plt.colorbar(sc)
    cbar.set_label("retrieval.b")
    plt.xlabel("Salamander Singleton Ratio on Test")
    plt.ylabel("Salamander Validation ARI")
    plt.title("Salamander: High Singletons Persist Even in Better Runs")

    for name in ("003/b300", "003/b100", "006/b100-k200-mutual", "006/b050-k050-mutual"):
        if name in labels:
            i = labels.index(name)
            plt.annotate(name, (xs[i], ys[i]), textcoords="offset points", xytext=(6, 4), fontsize=8)

    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig02_salamander_singletons_vs_ari.png", dpi=220)
    plt.close()


def _parse_b(name: str) -> int | None:
    m = re.fullmatch(r"b(\d+)", name)
    if not m:
        return None
    return int(m.group(1))


def fig_budget_sweep(fig_dir: Path, runs: list[RunRow]) -> None:
    budget_runs = [r for r in runs if r.experiment_group.startswith("003-")]
    parsed = []
    for r in budget_runs:
        b = _parse_b(r.run_key)
        if b is None:
            continue
        parsed.append((b, r))
    parsed.sort(key=lambda x: x[0])
    if not parsed:
        return

    b_vals = [b for b, _ in parsed]
    lynx = [r.datasets["LynxID2025"].ari for _, r in parsed]
    salamander = [r.datasets["SalamanderID2025"].ari for _, r in parsed]
    turtle = [r.datasets["SeaTurtleID2022"].ari for _, r in parsed]
    macro = [r.macro_ari_labeled for _, r in parsed]
    sal_clusters = [r.datasets["SalamanderID2025"].n_clusters for _, r in parsed]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(b_vals, lynx, marker="o", label="Lynx ARI", color="#577590")
    ax1.plot(b_vals, salamander, marker="o", label="Salamander ARI", color="#f3722c")
    ax1.plot(b_vals, turtle, marker="o", label="SeaTurtle ARI", color="#43aa8b")
    ax1.plot(b_vals, macro, marker="s", linewidth=2.0, label="Macro ARI", color="#1d3557")
    ax1.set_xscale("log")
    ax1.set_xlabel("retrieval.b (log scale)")
    ax1.set_ylabel("Validation ARI")
    ax1.set_title("Budget Sweep (Experiment 003): More Local Coverage Helps")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(b_vals, sal_clusters, linestyle="--", marker="^", color="#6a4c93", label="Salamander #clusters")
    ax2.set_ylabel("Salamander Test Clusters")
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_budget_sweep_tradeoff.png", dpi=220)
    plt.close(fig)


def _parse_kv_run(run_key: str) -> tuple[int | str | None, int | None]:
    m = re.fullmatch(r"b(\d+)-k(\d+|all)-mutual", run_key)
    if not m:
        return None, None
    b = int(m.group(1))
    k_raw = m.group(2)
    if k_raw == "all":
        return "all", b
    return int(k_raw), b


def fig_k_vs_b_heatmap(fig_dir: Path, runs: list[RunRow]) -> None:
    rows = [r for r in runs if r.experiment_group.startswith("006-")]
    k_order: list[int | str] = [50, 100, 200, "all"]
    b_order: list[int] = [50, 100]
    grid = np.full((len(b_order), len(k_order)), np.nan, dtype=np.float32)
    annotations = [["" for _ in k_order] for _ in b_order]

    for r in rows:
        k, b = _parse_kv_run(r.run_key)
        if k is None or b is None or "SalamanderID2025" not in r.datasets:
            continue
        sal = r.datasets["SalamanderID2025"]
        if sal.ari is None:
            continue
        if b not in b_order or k not in k_order:
            continue
        i = b_order.index(b)
        j = k_order.index(k)
        grid[i, j] = float(sal.ari)
        comp = r.salamander_components if r.salamander_components is not None else "?"
        annotations[i][j] = f"{sal.ari:.3f}\ncomp={comp}"

    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(grid, cmap="YlGnBu", vmin=np.nanmin(grid), vmax=np.nanmax(grid), aspect="auto")
    ax.set_xticks(range(len(k_order)))
    ax.set_xticklabels([str(k) for k in k_order])
    ax.set_yticks(range(len(b_order)))
    ax.set_yticklabels([str(b) for b in b_order])
    ax.set_xlabel("retrieval.k")
    ax.set_ylabel("retrieval.b")
    ax.set_title("Experiment 006: Salamander ARI Across k and b")

    for i in range(len(b_order)):
        for j in range(len(k_order)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, annotations[i][j], ha="center", va="center", fontsize=8)
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color="#666666")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Salamander Validation ARI")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_k_vs_b_salamander_heatmap.png", dpi=220)
    plt.close(fig)


def fig_salamander_weights(fig_dir: Path, runs: list[RunRow]) -> None:
    target = None
    for r in runs:
        if r.experiment_group.startswith("003-") and r.run_key == "b300":
            target = r
            break
    if target is None:
        return
    sal = target.datasets.get("SalamanderID2025")
    if sal is None or not sal.weights:
        return
    items = sorted(sal.weights.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]

    plt.figure(figsize=(9, 4.5))
    bars = plt.bar(names, vals, color="#90be6d", edgecolor="black", linewidth=0.4)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Learned Weight")
    plt.title("Best Run (b300): Salamander Fusion Weights")
    for bar, v in zip(bars, vals):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    plt.ylim(0, max(vals) + 0.08)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig05_b300_salamander_weights.png", dpi=220)
    plt.close()


LEADERBOARD_2026_02_23: list[tuple[str, float]] = [
    ("vishsub", 0.35316),
    ("evnsnclr", 0.34466),
    ("Sreevaatsav Bavana", 0.32528),
    ("Vperson UCLA", 0.28986),
    ("Paul Jarski", 0.28748),
    ("Shishimaru", 0.28480),
    ("M.I.A", 0.27226),
    ("Thyme", 0.26802),
    ("Oscar Le", 0.25048),
    ("Bull", 0.23261),
]


def fig_leaderboard(fig_dir: Path) -> None:
    teams = [t for t, _ in LEADERBOARD_2026_02_23[:10]][::-1]
    scores = [s for _, s in LEADERBOARD_2026_02_23[:10]][::-1]
    colors = ["#bc4749" if t == "evnsnclr" else "#adb5bd" for t in teams]

    plt.figure(figsize=(9.5, 5.5))
    bars = plt.barh(teams, scores, color=colors, edgecolor="black", linewidth=0.4)
    for bar, score in zip(bars, scores):
        plt.text(score + 0.0015, bar.get_y() + bar.get_height() / 2, f"{score:.5f}", va="center", fontsize=8)
    plt.xlabel("Kaggle Public Score")
    plt.title("AnimalCLEF 2026 Public Leaderboard Snapshot (2026-02-23)")
    plt.xlim(0.20, 0.365)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig06_kaggle_leaderboard_snapshot.png", dpi=220)
    plt.close()


def main() -> None:
    reports_dir = Path(__file__).resolve().parent
    project_root = reports_dir.parent
    assets_dir = reports_dir / "assets"
    figures_dir = assets_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(project_root)
    write_tables(assets_dir, runs)
    write_dataset_identity_stats(project_root, assets_dir)
    fig_pipeline_overview(figures_dir)
    fig_overall_ranking(figures_dir, runs)
    fig_salamander_fragmentation(figures_dir, runs)
    fig_budget_sweep(figures_dir, runs)
    fig_k_vs_b_heatmap(figures_dir, runs)
    fig_salamander_weights(figures_dir, runs)
    fig_leaderboard(figures_dir)

    print(f"Wrote assets to: {assets_dir}")


if __name__ == "__main__":
    main()
