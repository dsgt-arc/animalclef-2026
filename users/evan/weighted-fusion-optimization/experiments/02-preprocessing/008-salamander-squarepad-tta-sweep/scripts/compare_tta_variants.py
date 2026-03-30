#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


VAL_METRICS = [
    "ari_components",
    "ari_selected",
    "pairwise_f1",
    "bcubed_f1",
    "pred_n_clusters",
    "pred_singleton_rate",
]

TEST_METRICS = [
    "n_test",
    "n_clusters_test",
    "n_singletons_test",
    "singleton_rate_test",
    "max_cluster_size_test",
    "largest_cluster_share_test",
]

VARIANT_ORDER = ["tta_off", "tta_hflip", "tta_vflip", "tta_hflip_vflip"]
VARIANT_LABELS = {
    "tta_off": "TTA Off",
    "tta_hflip": "TTA HFlip",
    "tta_vflip": "TTA VFlip",
    "tta_hflip_vflip": "TTA HFlip+VFlip",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Salamander TTA variants")
    parser.add_argument("--tta-off-dir", type=str, required=True)
    parser.add_argument("--tta-hflip-dir", type=str, required=True)
    parser.add_argument("--tta-vflip-dir", type=str, required=True)
    parser.add_argument("--tta-hflip-vflip-dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="SalamanderID2025")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _cluster_profile(path: Path) -> dict[str, float | int]:
    df = pd.read_csv(path)
    counts = df["cluster"].astype(str).value_counts()
    n_test = int(len(df))
    n_clusters = int(counts.shape[0])
    n_singletons = int((counts == 1).sum())
    max_cluster_size = int(counts.max()) if not counts.empty else 0
    largest_cluster_share = float(max_cluster_size / max(1, n_test))
    return {
        "n_test": n_test,
        "n_clusters_test": n_clusters,
        "n_singletons_test": n_singletons,
        "singleton_rate_test": float(n_singletons / max(1, n_clusters)),
        "max_cluster_size_test": max_cluster_size,
        "largest_cluster_share_test": largest_cluster_share,
    }


def _extract_run(run_dir: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(run_dir / "summary.json")
    ds = summary[dataset]
    val = ds.get("val", {}) or {}
    return {
        "experiment_name": ds.get("experiment_name"),
        "fusion_method": ds.get("fusion_method_resolved", ds.get("fusion_method")),
        "backend": ds.get("backend"),
        "val": {key: val.get(key) for key in VAL_METRICS + ["components_threshold"]},
        "test_cluster_profile": _cluster_profile(run_dir / dataset / "clusters.csv"),
    }


def _delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return float(a) - float(b)
    except Exception:
        return None


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _ranking(variants: dict[str, dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    sortable = []
    for name, run in variants.items():
        value = run["val"].get(metric)
        if value is None:
            continue
        sortable.append((name, float(value)))
    sortable.sort(key=lambda item: item[1], reverse=True)
    return [
        {"rank": idx + 1, "variant": name, "label": VARIANT_LABELS[name], "value": value}
        for idx, (name, value) in enumerate(sortable)
    ]


def _build_report(variants: dict[str, dict[str, Any]], dirs: dict[str, Path], dataset: str) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "variant_dirs": {name: str(path) for name, path in dirs.items()},
        "variants": variants,
        "rankings": {
            "ari_selected": _ranking(variants, "ari_selected"),
            "pairwise_f1": _ranking(variants, "pairwise_f1"),
            "bcubed_f1": _ranking(variants, "bcubed_f1"),
        },
        "delta_vs_tta_off": {
            "val": {
                metric: {
                    name: _delta(
                        variants[name]["val"].get(metric),
                        variants["tta_off"]["val"].get(metric),
                    )
                    for name in VARIANT_ORDER
                    if name != "tta_off"
                }
                for metric in VAL_METRICS
            },
            "test_cluster_profile": {
                metric: {
                    name: _delta(
                        variants[name]["test_cluster_profile"].get(metric),
                        variants["tta_off"]["test_cluster_profile"].get(metric),
                    )
                    for name in VARIANT_ORDER
                    if name != "tta_off"
                }
                for metric in TEST_METRICS
                if metric != "n_test"
            },
        },
    }


def _metric_row(variants: dict[str, dict[str, Any]], key: str, metric: str) -> str:
    values = [variants[name][key].get(metric) for name in VARIANT_ORDER]
    return f"| {metric} | " + " | ".join(_fmt(value) for value in values) + " |"


def _delta_row(variants: dict[str, dict[str, Any]], key: str, metric: str) -> str:
    control = variants["tta_off"][key].get(metric)
    deltas = [_delta(variants[name][key].get(metric), control) for name in VARIANT_ORDER[1:]]
    return f"| {metric} | " + " | ".join(_fmt(value) for value in deltas) + " |"


def _build_markdown(report: dict[str, Any]) -> str:
    variants = report["variants"]
    lines = [f"# TTA Variant Comparison: {report['dataset']}", ""]
    for name in VARIANT_ORDER:
        lines.append(f"{VARIANT_LABELS[name]} dir: `{report['variant_dirs'][name]}`")
    lines.extend(["", "## ARI Ranking", "", "| Rank | Variant | ari_selected |", "| --- | --- | ---: |"])
    for row in report["rankings"]["ari_selected"]:
        lines.append(f"| {row['rank']} | {row['label']} | {_fmt(row['value'])} |")
    lines.extend(["", "## Validation Metrics", ""])
    lines.append("| Metric | TTA Off | TTA HFlip | TTA VFlip | TTA HFlip+VFlip |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for metric in VAL_METRICS:
        lines.append(_metric_row(variants, "val", metric))
    lines.extend(["", "## Validation Deltas vs TTA Off", ""])
    lines.append("| Metric | TTA HFlip | TTA VFlip | TTA HFlip+VFlip |")
    lines.append("| --- | ---: | ---: | ---: |")
    for metric in VAL_METRICS:
        lines.append(_delta_row(variants, "val", metric))
    lines.extend(["", "## Test Cluster Profile", ""])
    lines.append("| Metric | TTA Off | TTA HFlip | TTA VFlip | TTA HFlip+VFlip |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for metric in TEST_METRICS:
        lines.append(_metric_row(variants, "test_cluster_profile", metric))
    lines.extend(["", "## Test Cluster Deltas vs TTA Off", ""])
    lines.append("| Metric | TTA HFlip | TTA VFlip | TTA HFlip+VFlip |")
    lines.append("| --- | ---: | ---: | ---: |")
    for metric in TEST_METRICS:
        if metric == "n_test":
            continue
        lines.append(_delta_row(variants, "test_cluster_profile", metric))
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    dirs = {
        "tta_off": Path(args.tta_off_dir).expanduser().resolve(),
        "tta_hflip": Path(args.tta_hflip_dir).expanduser().resolve(),
        "tta_vflip": Path(args.tta_vflip_dir).expanduser().resolve(),
        "tta_hflip_vflip": Path(args.tta_hflip_vflip_dir).expanduser().resolve(),
    }
    variants = {name: _extract_run(path, args.dataset) for name, path in dirs.items()}
    report = _build_report(variants, dirs, args.dataset)

    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else dirs["tta_off"].parent / "comparison_tta_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else dirs["tta_off"].parent / "comparison_tta_variants.md"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(_build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "output_json": str(output_json),
                "output_md": str(output_md),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
