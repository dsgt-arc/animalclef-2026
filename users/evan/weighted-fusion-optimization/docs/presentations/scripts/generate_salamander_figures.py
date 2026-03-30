#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


REPO_ROOT = Path(__file__).resolve().parents[3]
PRESENTATIONS_DIR = REPO_ROOT / "docs" / "presentations"
DEFAULT_MANIFEST = PRESENTATIONS_DIR / "salamander_figure_manifest.json"
DEFAULT_OUTPUT_DIR = PRESENTATIONS_DIR / "artifacts" / "salamander-figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate presentation-ready Salamander figures from reviewed experiment artifacts."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(DEFAULT_MANIFEST),
        help=f"Figure manifest path (default: {DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory for generated figures (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=("png", "svg"),
        help="Image format for generated plots (default: png).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Figure DPI for raster outputs (default: 200).",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_repo_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _dig(obj: dict[str, Any], path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
            continue
        raise KeyError(f"Could not resolve path '{path}' at segment '{part}'.")
    return cur


def _wrap_label(value: str, *, width: int = 24) -> str:
    return "\n".join(textwrap.wrap(str(value), width=width)) or str(value)


def _fmt_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def _style(theme: dict[str, str]) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": theme["background"],
            "axes.facecolor": theme["background"],
            "savefig.facecolor": theme["background"],
            "axes.edgecolor": theme["grid"],
            "axes.labelcolor": theme["text"],
            "text.color": theme["text"],
            "xtick.color": theme["text"],
            "ytick.color": theme["text"],
            "grid.color": theme["grid"],
            "font.size": 11,
            "axes.titleweight": "bold",
        }
    )


def _record_from_single_summary(
    spec: dict[str, Any],
    dataset: str,
) -> dict[str, Any]:
    path = _resolve_repo_path(spec["path"])
    summary = _load_json(path)
    dataset_summary = summary[dataset]
    value = float(_dig(dataset_summary, spec["metric_path"]))
    std = None
    if spec.get("std_metric_path"):
        std = float(_dig(dataset_summary, spec["std_metric_path"]))
    return {
        "label": spec["label"],
        "value": value,
        "std": std,
        "citation": spec.get("citation"),
        "source_paths": [str(path)],
    }


def _record_from_cv_summary(
    spec: dict[str, Any],
    dataset: str,
) -> dict[str, Any]:
    path = _resolve_repo_path(spec["path"])
    summary = _load_json(path)
    dataset_summary = summary["per_dataset"][dataset]
    value = float(_dig(dataset_summary, spec["metric_path"]))
    std = None
    if spec.get("std_metric_path"):
        std = float(_dig(dataset_summary, spec["std_metric_path"]))
    return {
        "label": spec["label"],
        "value": value,
        "std": std,
        "citation": spec.get("citation"),
        "source_paths": [str(path)],
    }


def _record_from_fold_summaries(
    spec: dict[str, Any],
    dataset: str,
) -> dict[str, Any]:
    glob_pattern = spec["glob"]
    matches = sorted(REPO_ROOT.glob(glob_pattern))
    if not matches:
        raise FileNotFoundError(f"No fold summaries matched: {glob_pattern}")
    values: list[float] = []
    for path in matches:
        summary = _load_json(path)
        dataset_summary = summary[dataset]
        values.append(float(_dig(dataset_summary, spec["metric_path"])))
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "label": spec["label"],
        "value": float(statistics.fmean(values)),
        "std": float(std),
        "citation": spec.get("citation"),
        "source_paths": [str(path) for path in matches],
    }


def _load_record(spec: dict[str, Any], dataset: str) -> dict[str, Any]:
    source_type = spec["source_type"]
    if source_type == "literal":
        return {
            "label": spec["label"],
            "value": float(spec["value"]),
            "std": float(spec["std"]) if spec.get("std") is not None else None,
            "citation": spec.get("citation"),
            "source_paths": [spec.get("citation")] if spec.get("citation") else [],
        }
    if source_type == "single_summary":
        return _record_from_single_summary(spec, dataset)
    if source_type == "cv_summary":
        return _record_from_cv_summary(spec, dataset)
    if source_type == "fold_summaries":
        return _record_from_fold_summaries(spec, dataset)
    raise ValueError(f"Unsupported source_type: {source_type}")


def _comparison_records(
    comparison_path: Path,
    metric_key: str,
    include_variants: list[str] | None = None,
) -> list[dict[str, Any]]:
    report = _load_json(comparison_path)
    rows = report.get("variants", [])
    by_name = {str(row["name"]): row for row in rows}
    order = include_variants or sorted(by_name)
    records = []
    for name in order:
        row = by_name[name]
        metric_summary = row["metrics"][metric_key]
        records.append(
            {
                "label": name,
                "value": float(metric_summary["mean"]),
                "std": float(metric_summary["std"]),
                "citation": str(comparison_path),
                "source_paths": [str(comparison_path)],
            }
        )
    return records


def _cv_per_fold(path: Path, dataset: str, metric_key: str) -> list[tuple[int, float]]:
    summary = _load_json(path)
    per_fold = summary["per_dataset"][dataset]["per_fold"]
    values: list[tuple[int, float]] = []
    for row in per_fold:
        values.append((int(row["fold_index"]), float(row[metric_key])))
    return sorted(values, key=lambda item: item[0])


def _bar_color(theme: dict[str, str], idx: int, *, negative: bool = False) -> str:
    if negative:
        return theme["negative"]
    return theme["accent"] if idx % 2 == 0 else theme["positive"]


def _save_figure(fig: plt.Figure, out_path: Path, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_metric_series(
    fig_spec: dict[str, Any],
    dataset: str,
    theme: dict[str, str],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    records = [_load_record(record, dataset) for record in fig_spec["records"]]
    values = [record["value"] for record in records]
    stds = [record["std"] for record in records]
    max_value = max(values + [line.get("value", 0.0) for line in fig_spec.get("reference_lines", [])])
    fig_height = max(4.5, 1.0 + 0.75 * len(records))
    fig, ax = plt.subplots(figsize=(10, fig_height))
    positions = list(range(len(records)))
    colors = [_bar_color(theme, idx, negative="negative" in fig_spec["id"]) for idx in positions]
    ax.barh(
        positions,
        values,
        xerr=[0.0 if value is None else value for value in stds],
        color=colors,
        edgecolor="none",
        alpha=0.9,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels([_wrap_label(record["label"]) for record in records])
    ax.invert_yaxis()
    ax.set_xlabel(fig_spec.get("ylabel", "Value"))
    ax.set_title(fig_spec["title"], loc="left", pad=12)
    if fig_spec.get("subtitle"):
        ax.text(
            0.0,
            1.02,
            fig_spec["subtitle"],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
        )
    ax.xaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_xlim(0.0, max_value * 1.18 if max_value > 0 else 1.0)
    offset = max_value * 0.015 if max_value > 0 else 0.01
    for idx, record in enumerate(records):
        label = _fmt_float(record["value"])
        if record["std"] is not None:
            label = f"{label} +/- {_fmt_float(record['std'])}"
        ax.text(record["value"] + offset, idx, label, va="center", ha="left", fontsize=10)
    for line in fig_spec.get("reference_lines", []):
        ax.axvline(float(line["value"]), color=theme["neutral"], linestyle="--", linewidth=1.5)
        ax.text(
            float(line["value"]) + offset,
            len(records) - 0.35,
            line["label"],
            rotation=90,
            va="top",
            ha="left",
            fontsize=9,
            color=theme["neutral"],
        )
    _save_figure(fig, out_path, dpi)
    return {
        "status": "ok",
        "record_count": len(records),
        "sources": sum((record["source_paths"] for record in records), start=[]),
    }


def _plot_dataset_profile(
    fig_spec: dict[str, Any],
    theme: dict[str, str],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axis("off")
    ax.set_title(fig_spec["title"], loc="left", pad=16)
    ax.text(0.0, 0.95, fig_spec["subtitle"], transform=ax.transAxes, ha="left", va="top", fontsize=11)
    cards = fig_spec["cards"]
    x_positions = [0.02, 0.52, 0.02, 0.52]
    y_positions = [0.52, 0.52, 0.10, 0.10]
    width = 0.42
    height = 0.28
    for idx, card in enumerate(cards):
        x0 = x_positions[idx]
        y0 = y_positions[idx]
        patch = FancyBboxPatch(
            (x0, y0),
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=0,
            facecolor=theme["accent"] if idx % 2 == 0 else theme["positive"],
            alpha=0.95,
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(x0 + 0.03, y0 + 0.20, card["label"], transform=ax.transAxes, fontsize=12, color="white", weight="bold")
        ax.text(x0 + 0.03, y0 + 0.09, card["value"], transform=ax.transAxes, fontsize=24, color="white", weight="bold")
        ax.text(x0 + 0.03, y0 + 0.03, card["note"], transform=ax.transAxes, fontsize=10, color="white")
    _save_figure(fig, out_path, dpi)
    return {"status": "ok", "record_count": len(cards), "sources": fig_spec.get("sources", [])}


def _plot_comparison_panels(
    fig_spec: dict[str, Any],
    theme: dict[str, str],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    panels = fig_spec["panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 5), sharey=False)
    if len(panels) == 1:
        axes = [axes]
    fig.suptitle(fig_spec["title"], x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.92, fig_spec["subtitle"], ha="left", va="top", fontsize=10)
    all_sources: list[str] = []
    for ax, panel in zip(axes, panels):
        comparison_path = _resolve_repo_path(panel["comparison_path"])
        records = _comparison_records(comparison_path, panel["metric_key"], panel.get("variants"))
        positions = list(range(len(records)))
        values = [record["value"] for record in records]
        stds = [record["std"] or 0.0 for record in records]
        colors = [_bar_color(theme, idx) for idx in positions]
        ax.barh(positions, values, xerr=stds, color=colors, edgecolor="none")
        ax.set_yticks(positions)
        ax.set_yticklabels([_wrap_label(record["label"], width=18) for record in records])
        ax.invert_yaxis()
        ax.set_title(panel["title"], loc="left", fontsize=11)
        ax.xaxis.grid(True, alpha=0.4)
        ax.set_axisbelow(True)
        max_value = max(values)
        ax.set_xlim(0.0, max_value * 1.18 if max_value > 0 else 1.0)
        offset = max_value * 0.02 if max_value > 0 else 0.01
        for idx, record in enumerate(records):
            ax.text(record["value"] + offset, idx, _fmt_float(record["value"]), va="center", ha="left", fontsize=9)
        all_sources.extend(record["source_paths"][0] for record in records)
    _save_figure(fig, out_path, dpi)
    return {"status": "ok", "record_count": sum(len(panel.get("variants", [])) for panel in panels), "sources": all_sources}


def _plot_fold_deltas(
    fig_spec: dict[str, Any],
    dataset: str,
    theme: dict[str, str],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    baseline_path = _resolve_repo_path(fig_spec["baseline"]["path"])
    candidate_path = _resolve_repo_path(fig_spec["candidate"]["path"])
    baseline = dict(_cv_per_fold(baseline_path, dataset, fig_spec["metric_key"]))
    candidate = dict(_cv_per_fold(candidate_path, dataset, fig_spec["metric_key"]))
    fold_indices = sorted(set(baseline) & set(candidate))
    deltas = [candidate[idx] - baseline[idx] for idx in fold_indices]
    colors = [theme["positive"] if delta >= 0 else theme["negative"] for delta in deltas]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(fold_indices, deltas, color=colors, width=0.7)
    ax.axhline(0.0, color=theme["neutral"], linewidth=1.5)
    mean_delta = statistics.fmean(deltas) if deltas else 0.0
    ax.set_title(fig_spec["title"], loc="left", pad=12)
    ax.text(0.0, 1.02, fig_spec["subtitle"], transform=ax.transAxes, ha="left", va="bottom", fontsize=10)
    ax.set_xlabel("Fold")
    ax.set_ylabel("ARI delta")
    ax.set_xticks(fold_indices)
    ymax = max(abs(delta) for delta in deltas) if deltas else 0.05
    ax.set_ylim(-ymax * 1.35, ymax * 1.35)
    for idx, delta in zip(fold_indices, deltas):
        va = "bottom" if delta >= 0 else "top"
        pad = ymax * 0.06
        ax.text(idx, delta + (pad if delta >= 0 else -pad), f"{delta:+.4f}", ha="center", va=va, fontsize=9)
    ax.text(
        0.99,
        0.05,
        f"Mean delta: {mean_delta:+.4f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox={"facecolor": "white", "edgecolor": theme["grid"], "boxstyle": "round,pad=0.3"},
    )
    _save_figure(fig, out_path, dpi)
    return {"status": "ok", "record_count": len(deltas), "sources": [str(baseline_path), str(candidate_path)]}


def _summary_payload(path: Path, dataset: str) -> dict[str, Any]:
    return _load_json(path)[dataset]


def _plot_retrieval_tradeoff(
    fig_spec: dict[str, Any],
    dataset: str,
    theme: dict[str, str],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    loaded = []
    for record in fig_spec["records"]:
        path = _resolve_repo_path(record["path"])
        loaded.append((record["label"], path, _summary_payload(path, dataset)))

    perf_metrics = [
        ("ARI", "val.ari_selected"),
        ("Pairwise F1", "val.pairwise_f1"),
        ("BCubed F1", "val.bcubed_f1"),
    ]
    graph_metrics = [
        ("Val cross-ID edge rate", "graph_diagnostics.val.cross_identity_edge_rate_after_prune"),
        ("Test edges after prune", "graph_diagnostics.test.n_edges_after_prune"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(fig_spec["title"], x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.92, fig_spec["subtitle"], ha="left", va="top", fontsize=10)

    for ax, metrics, title in zip(axes, (perf_metrics, graph_metrics), ("Performance", "Graph safety")):
        positions = list(range(len(metrics)))
        height = 0.35
        for idx, (label, _, payload) in enumerate(loaded):
            vals = [float(_dig(payload, metric_path)) for _, metric_path in metrics]
            offsets = [pos + (idx - 0.5) * height for pos in positions]
            ax.barh(
                offsets,
                vals,
                height=height,
                label=label,
                color=_bar_color(theme, idx),
                edgecolor="none",
            )
        ax.set_yticks(positions)
        ax.set_yticklabels([metric_label for metric_label, _ in metrics])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11)
        ax.xaxis.grid(True, alpha=0.4)
        ax.set_axisbelow(True)
    axes[1].legend(loc="lower right", frameon=False)
    _save_figure(fig, out_path, dpi)
    return {"status": "ok", "record_count": len(loaded), "sources": [str(path) for _, path, _ in loaded]}


def _plot_local_combo(
    fig_spec: dict[str, Any],
    dataset: str,
    theme: dict[str, str],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    comparison_path = _resolve_repo_path(fig_spec["comparison_path"])
    records = _comparison_records(
        comparison_path,
        fig_spec["comparison_metric_key"],
        fig_spec.get("comparison_variants"),
    )
    bootstrap = [_load_record(record, dataset) for record in fig_spec["bootstrap_records"]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(fig_spec["title"], x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.92, fig_spec["subtitle"], ha="left", va="top", fontsize=10)

    positions = list(range(len(records)))
    axes[0].barh(
        positions,
        [record["value"] for record in records],
        xerr=[record["std"] or 0.0 for record in records],
        color=[_bar_color(theme, idx) for idx in positions],
        edgecolor="none",
    )
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([_wrap_label(record["label"], width=18) for record in records])
    axes[0].invert_yaxis()
    axes[0].set_title("Square-pad ALIKED operating points", loc="left", fontsize=11)
    axes[0].set_xlabel("ARI selected")
    axes[0].xaxis.grid(True, alpha=0.4)

    right_positions = list(range(len(bootstrap)))
    axes[1].barh(
        right_positions,
        [record["value"] for record in bootstrap],
        color=[_bar_color(theme, idx) for idx in right_positions],
        edgecolor="none",
    )
    axes[1].set_yticks(right_positions)
    axes[1].set_yticklabels([record["label"] for record in bootstrap])
    axes[1].invert_yaxis()
    axes[1].set_title("Raw-A0 shortlist budget bootstrap", loc="left", fontsize=11)
    axes[1].set_xlabel("ARI selected")
    axes[1].xaxis.grid(True, alpha=0.4)

    _save_figure(fig, out_path, dpi)
    return {
        "status": "ok",
        "record_count": len(records) + len(bootstrap),
        "sources": [str(comparison_path)] + sum((record["source_paths"] for record in bootstrap), start=[]),
    }


def _copy_or_placeholder(
    fig_spec: dict[str, Any],
    theme: dict[str, str],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    source = _resolve_repo_path(fig_spec["source"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        shutil.copy2(source, out_path)
        return {"status": "copied", "record_count": 1, "sources": [str(source)]}

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    ax.set_title(fig_spec["title"], loc="left", pad=12)
    message = textwrap.fill(fig_spec["missing_message"], width=48)
    ax.text(
        0.5,
        0.55,
        message,
        ha="center",
        va="center",
        fontsize=14,
        color=theme["text"],
        bbox={"facecolor": "white", "edgecolor": theme["grid"], "boxstyle": "round,pad=0.6"},
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.18,
        f"Expected source: {source.relative_to(REPO_ROOT)}",
        ha="center",
        va="center",
        fontsize=9,
        color=theme["neutral"],
        transform=ax.transAxes,
    )
    _save_figure(fig, out_path, dpi)
    return {"status": "placeholder", "record_count": 1, "sources": [str(source)]}


def _render_figure(
    fig_spec: dict[str, Any],
    dataset: str,
    theme: dict[str, str],
    out_dir: Path,
    image_format: str,
    dpi: int,
) -> dict[str, Any]:
    output_name = fig_spec["output"]
    if Path(output_name).suffix != f".{image_format}":
        output_name = f"{Path(output_name).stem}.{image_format}"
    out_path = out_dir / output_name
    kind = fig_spec["kind"]
    if kind == "dataset_profile":
        meta = _plot_dataset_profile(fig_spec, theme, out_path, dpi)
    elif kind == "metric_series":
        meta = _plot_metric_series(fig_spec, dataset, theme, out_path, dpi)
    elif kind == "comparison_panels":
        meta = _plot_comparison_panels(fig_spec, theme, out_path, dpi)
    elif kind == "fold_delta_pair":
        meta = _plot_fold_deltas(fig_spec, dataset, theme, out_path, dpi)
    elif kind == "retrieval_tradeoff":
        meta = _plot_retrieval_tradeoff(fig_spec, dataset, theme, out_path, dpi)
    elif kind == "local_combo":
        meta = _plot_local_combo(fig_spec, dataset, theme, out_path, dpi)
    elif kind == "copy_image":
        meta = _copy_or_placeholder(fig_spec, theme, out_path, dpi)
    else:
        raise ValueError(f"Unsupported figure kind: {kind}")

    return {
        "id": fig_spec["id"],
        "kind": kind,
        "slide_hint": fig_spec.get("slide_hint"),
        "output_path": str(out_path),
        "status": meta["status"],
        "record_count": meta["record_count"],
        "sources": sorted(set(meta["sources"] + fig_spec.get("sources", []))),
    }


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _load_json(manifest_path)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = str(manifest["dataset"])
    theme = manifest["theme"]
    _style(theme)

    outputs = []
    for fig_spec in manifest["figures"]:
        outputs.append(
            _render_figure(
                fig_spec,
                dataset=dataset,
                theme=theme,
                out_dir=out_dir,
                image_format=args.format,
                dpi=args.dpi,
            )
        )

    runtime_manifest = {
        "dataset": dataset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "output_dir": str(out_dir),
        "figures": outputs,
    }
    runtime_manifest_path = out_dir / "figure_manifest.json"
    runtime_manifest_path.write_text(json.dumps(runtime_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(runtime_manifest, indent=2))


if __name__ == "__main__":
    main()
