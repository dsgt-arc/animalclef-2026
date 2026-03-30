#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = [
    "ari_selected",
    "pairwise_f1",
    "bcubed_f1",
    "pred_n_clusters",
    "pred_singleton_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare cross-validation summaries across experiment variants")
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="Variant spec in the form name=/path/to/cross_val_or_cv_summary.json",
    )
    parser.add_argument("--dataset", type=str, default="SalamanderID2025")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    return parser.parse_args()


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_variant(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Variant spec must be name=path, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    path = Path(raw_path).expanduser().resolve()
    if path.is_dir():
        path = path / "cv_summary.json"
    return name, path


def _extract_variant(name: str, path: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(path)
    per_dataset = summary.get("per_dataset", {})
    dataset_summary = per_dataset.get(dataset, {})
    metrics = {}
    for metric in METRICS:
        metric_summary = dataset_summary.get(metric, {})
        metrics[metric] = {
            "mean": metric_summary.get("mean"),
            "std": metric_summary.get("std"),
            "min": metric_summary.get("min"),
            "max": metric_summary.get("max"),
            "n": metric_summary.get("n"),
        }
    return {
        "name": name,
        "path": str(path),
        "dataset": dataset,
        "n_folds_with_data": dataset_summary.get("n_folds_with_data"),
        "metrics": metrics,
        "timing": (summary.get("overall", {}) or {}).get("timing", {}),
    }


def _ranking(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    sortable = []
    for row in rows:
        value = row["metrics"][metric]["mean"]
        if value is None:
            continue
        sortable.append((row["name"], float(value)))
    sortable.sort(key=lambda item: item[1], reverse=True)
    return [
        {"rank": idx + 1, "name": name, "value": value}
        for idx, (name, value) in enumerate(sortable)
    ]


def _build_report(rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "variants": rows,
        "rankings": {
            metric: _ranking(rows, metric)
            for metric in ("ari_selected", "pairwise_f1", "bcubed_f1")
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Cross-Validation Comparison: {report['dataset']}", ""]
    lines.append("## ARI Ranking")
    lines.append("")
    lines.append("| Rank | Variant | Mean ari_selected |")
    lines.append("| --- | --- | ---: |")
    for row in report["rankings"]["ari_selected"]:
        lines.append(f"| {row['rank']} | {row['name']} | {_fmt(row['value'])} |")
    lines.append("")
    lines.append("## Variant Summary")
    lines.append("")
    lines.append("| Variant | Folds | Mean ARI | Std ARI | Mean Pairwise F1 | Mean BCubed F1 | Mean Singleton Rate | Mean Pred Clusters | Mean Seconds/Fold |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report["variants"]:
        metrics = row["metrics"]
        timing = row["timing"] or {}
        lines.append(
            f"| {row['name']} | {_fmt(row['n_folds_with_data'])} | "
            f"{_fmt(metrics['ari_selected']['mean'])} | {_fmt(metrics['ari_selected']['std'])} | "
            f"{_fmt(metrics['pairwise_f1']['mean'])} | {_fmt(metrics['bcubed_f1']['mean'])} | "
            f"{_fmt(metrics['pred_singleton_rate']['mean'])} | {_fmt(metrics['pred_n_clusters']['mean'])} | "
            f"{_fmt(timing.get('mean_per_fold_seconds'))} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = []
    for spec in args.variant:
        name, path = _resolve_variant(spec)
        rows.append(_extract_variant(name, path, args.dataset))
    report = _build_report(rows, args.dataset)

    default_parent = Path(args.variant[0].split("=", 1)[1]).expanduser().resolve()
    if default_parent.is_file():
        default_parent = default_parent.parent
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else default_parent / "comparison_cv_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else default_parent / "comparison_cv_variants.md"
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
