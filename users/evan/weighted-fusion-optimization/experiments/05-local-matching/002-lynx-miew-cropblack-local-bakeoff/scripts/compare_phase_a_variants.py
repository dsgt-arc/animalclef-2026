#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


VARIANT_META = {
    "raw-control": {"preprocessing": "none", "local_channel": "none"},
    "crop-black-control": {"preprocessing": "crop_black", "local_channel": "none"},
    "raw-wt-disk-lg": {"preprocessing": "none", "local_channel": "wt_disk_lg"},
    "raw-wt-aliked-lg": {"preprocessing": "none", "local_channel": "wt_aliked_lg"},
    "raw-wt-superpoint-lg": {"preprocessing": "none", "local_channel": "wt_superpoint_lg"},
    "crop-black-wt-disk-lg": {"preprocessing": "crop_black", "local_channel": "wt_disk_lg"},
    "crop-black-wt-aliked-lg": {"preprocessing": "crop_black", "local_channel": "wt_aliked_lg"},
    "crop-black-wt-superpoint-lg": {"preprocessing": "crop_black", "local_channel": "wt_superpoint_lg"},
}

VAL_METRICS = [
    "ari_selected",
    "pairwise_f1",
    "pairwise_recall",
    "bcubed_f1",
    "pred_n_clusters",
    "pred_singleton_rate",
    "components_threshold",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Lynx Phase A local-channel discovery variants")
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="Variant spec in the form name=/path/to/run_dir_or_summary.json",
    )
    parser.add_argument("--dataset", type=str, default="LynxID2025")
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


def _resolve_variant(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Variant spec must be name=path, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    path = Path(raw_path).expanduser().resolve()
    if path.is_file():
        path = path.parent
    return name, path


def _extract_variant(name: str, run_dir: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(run_dir / "summary.json")
    ds = summary[dataset]
    val = ds.get("val", {}) or {}
    graph_diag = (ds.get("graph_diagnostics", {}) or {}).get("val", {}) or {}
    pair_counts = ds.get("pair_counts", {}) or {}
    cluster_profile = _cluster_profile(run_dir / dataset / "clusters.csv")
    meta = VARIANT_META.get(name, {"preprocessing": "unknown", "local_channel": "unknown"})
    return {
        "name": name,
        "run_dir": str(run_dir),
        "dataset": dataset,
        "preprocessing": meta["preprocessing"],
        "local_channel": meta["local_channel"],
        "val": {metric: val.get(metric) for metric in VAL_METRICS},
        "graph_diagnostics": {
            "cross_identity_edge_rate_val": graph_diag.get("cross_identity_edge_rate_after_prune"),
        },
        "cluster_profile": cluster_profile,
        "pair_counts": {
            "val_local_pairs": pair_counts.get("val_local_pairs"),
            "test_local_pairs": pair_counts.get("test_local_pairs"),
        },
    }


def _ranking(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    sortable = []
    for row in rows:
        value = row["val"].get(metric)
        if value is None:
            continue
        sortable.append((row["name"], float(value)))
    sortable.sort(key=lambda item: item[1], reverse=True)
    return [
        {"rank": idx + 1, "name": name, "value": value}
        for idx, (name, value) in enumerate(sortable)
    ]


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _build_report(rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "variants": rows,
        "rankings": {
            metric: _ranking(rows, metric)
            for metric in ("ari_selected", "pairwise_recall", "pairwise_f1")
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Phase A Comparison: {report['dataset']}", ""]
    lines.append("## ARI Ranking")
    lines.append("")
    lines.append("| Rank | Variant | Preprocessing | Local Channel | ARI |")
    lines.append("| --- | --- | --- | --- | ---: |")
    for row in report["rankings"]["ari_selected"]:
        meta = VARIANT_META.get(row["name"], {"preprocessing": "unknown", "local_channel": "unknown"})
        lines.append(
            f"| {row['rank']} | {row['name']} | {meta['preprocessing']} | {meta['local_channel']} | {_fmt(row['value'])} |"
        )
    lines.append("")
    lines.append("## Pairwise Recall Ranking")
    lines.append("")
    lines.append("| Rank | Variant | Pairwise Recall |")
    lines.append("| --- | --- | ---: |")
    for row in report["rankings"]["pairwise_recall"]:
        lines.append(f"| {row['rank']} | {row['name']} | {_fmt(row['value'])} |")
    lines.append("")
    lines.append("## Variant Summary")
    lines.append("")
    lines.append(
        "| Variant | Prep | Local | ARI | Pairwise F1 | Pairwise Recall | BCubed F1 | Val Singleton Rate | Val Clusters | Threshold | Val X-ID Edge Rate | Val Local Pairs | Test Largest Cluster Share | Test Clusters |"
    )
    lines.append(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for row in report["variants"]:
        val = row["val"]
        test = row["cluster_profile"]
        graph = row["graph_diagnostics"]
        pair_counts = row["pair_counts"]
        lines.append(
            f"| {row['name']} | {row['preprocessing']} | {row['local_channel']} | "
            f"{_fmt(val['ari_selected'])} | {_fmt(val['pairwise_f1'])} | {_fmt(val['pairwise_recall'])} | {_fmt(val['bcubed_f1'])} | "
            f"{_fmt(val['pred_singleton_rate'])} | {_fmt(val['pred_n_clusters'])} | {_fmt(val['components_threshold'])} | "
            f"{_fmt(graph['cross_identity_edge_rate_val'])} | {_fmt(pair_counts['val_local_pairs'])} | "
            f"{_fmt(test['largest_cluster_share_test'])} | {_fmt(test['n_clusters_test'])} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = []
    for spec in args.variant:
        name, run_dir = _resolve_variant(spec)
        rows.append(_extract_variant(name, run_dir, args.dataset))
    report = _build_report(rows, args.dataset)

    default_parent = Path(args.variant[0].split("=", 1)[1]).expanduser().resolve()
    if default_parent.is_file():
        default_parent = default_parent.parent
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else default_parent / "comparison_phase_a_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else default_parent / "comparison_phase_a_variants.md"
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
