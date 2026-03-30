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

PAIR_METRICS = [
    "roc_auc",
    "pr_auc",
    "score_mean_pos",
    "score_mean_neg",
    "finite_score_rate",
]

VARIANT_ORDER = [
    "control_2ch",
    "body_2ch",
    "raw_aliked_count",
    "raw_aliked_ratio",
    "body_aliked_count",
    "body_aliked_ratio",
]

VARIANT_LABELS = {
    "control_2ch": "Control 2ch",
    "body_2ch": "Body 2ch",
    "raw_aliked_count": "Raw ALIKED Count",
    "raw_aliked_ratio": "Raw ALIKED Ratio",
    "body_aliked_count": "Body ALIKED Count",
    "body_aliked_ratio": "Body ALIKED Ratio",
}

MATCHER_PREFIXES = {
    "global": "global",
    "wt_aliked_lg": "wt_aliked_lg",
    "kornia_keynet_adalam": "kornia_keynet_adalam",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Salamander square-pad local variant sweep")
    parser.add_argument("--control-2ch-dir", type=str, required=True)
    parser.add_argument("--body-2ch-dir", type=str, required=True)
    parser.add_argument("--raw-aliked-count-dir", type=str, required=True)
    parser.add_argument("--raw-aliked-ratio-dir", type=str, required=True)
    parser.add_argument("--body-aliked-count-dir", type=str, required=True)
    parser.add_argument("--body-aliked-ratio-dir", type=str, required=True)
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


def _load_pair_metrics(run_dir: Path, dataset: str) -> dict[str, Any]:
    path = run_dir / "pair_benchmark" / dataset / "pair_benchmark_metrics.json"
    if not path.exists():
        return {}
    return _load_json(path)


def _find_matcher_metrics(metrics: dict[str, Any], prefix: str) -> tuple[str | None, dict[str, Any] | None]:
    if prefix in metrics:
        return prefix, metrics[prefix]
    for key in sorted(metrics.keys()):
        if key.startswith(prefix + "_"):
            return key, metrics[key]
    return None, None


def _extract_run(run_dir: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(run_dir / "summary.json")
    ds = summary[dataset]
    val = ds.get("val", {}) or {}
    local = ds.get("local", {}) or {}
    spot_local = (local.get("salamander_spot") or {})
    pair_metrics = _load_pair_metrics(run_dir, dataset)
    matcher_views = {
        label: {
            "matcher_key": key,
            "metrics": found or {},
        }
        for label, prefix in MATCHER_PREFIXES.items()
        for key, found in [_find_matcher_metrics(pair_metrics, prefix)]
    }
    return {
        "experiment_name": ds.get("experiment_name"),
        "fusion_method": ds.get("fusion_method_resolved", ds.get("fusion_method")),
        "backend": ds.get("backend"),
        "cluster_params": ds.get("cluster_params", {}),
        "local_mask_mode": spot_local.get("local_mask_mode", "raw"),
        "spot_applied": spot_local.get("applied"),
        "match_score_mode": local.get("match_score_mode", "matches"),
        "n_channels_wt": ds.get("n_channels_wt"),
        "n_channels_kornia": ds.get("n_channels_kornia"),
        "val": {key: val.get(key) for key in VAL_METRICS + ["components_threshold"]},
        "test_cluster_profile": _cluster_profile(run_dir / dataset / "clusters.csv"),
        "pair_benchmark": matcher_views,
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


def _metric_row(variants: dict[str, dict[str, Any]], key: str, metric: str) -> str:
    values = [variants[name][key].get(metric) for name in VARIANT_ORDER]
    return (
        f"| {metric} | "
        + " | ".join(_fmt(value) for value in values)
        + " |"
    )


def _control_delta_row(variants: dict[str, dict[str, Any]], key: str, metric: str) -> str:
    control = variants["control_2ch"][key].get(metric)
    deltas = [_delta(variants[name][key].get(metric), control) for name in VARIANT_ORDER[1:]]
    return f"| {metric} | " + " | ".join(_fmt(value) for value in deltas) + " |"


def _ranking(variants: dict[str, dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    sortable: list[tuple[str, float]] = []
    for name, run in variants.items():
        value = run["val"].get(metric)
        if value is None:
            continue
        sortable.append((name, float(value)))
    sortable.sort(key=lambda item: item[1], reverse=True)
    return [
        {
            "rank": idx + 1,
            "variant": name,
            "label": VARIANT_LABELS[name],
            "value": value,
        }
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
        "delta_vs_control_2ch": {
            "val": {
                metric: {
                    name: _delta(
                        variants[name]["val"].get(metric),
                        variants["control_2ch"]["val"].get(metric),
                    )
                    for name in VARIANT_ORDER
                    if name != "control_2ch"
                }
                for metric in VAL_METRICS
            },
            "test_cluster_profile": {
                metric: {
                    name: _delta(
                        variants[name]["test_cluster_profile"].get(metric),
                        variants["control_2ch"]["test_cluster_profile"].get(metric),
                    )
                    for name in VARIANT_ORDER
                    if name != "control_2ch"
                }
                for metric in TEST_METRICS
                if metric != "n_test"
            },
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    variants = report["variants"]
    lines: list[str] = []
    lines.append(f"# Square-Pad Local Variant Comparison: {report['dataset']}")
    lines.append("")
    for name in VARIANT_ORDER:
        lines.append(f"{VARIANT_LABELS[name]} dir: `{report['variant_dirs'][name]}`")
    lines.append("")
    lines.append("## Run Summary")
    lines.append("")
    for name in VARIANT_ORDER:
        run = variants[name]
        lines.append(
            f"- {VARIANT_LABELS[name]}: "
            f"experiment=`{run['experiment_name']}`, "
            f"mask=`{run['local_mask_mode']}`, "
            f"score=`{run['match_score_mode']}`, "
            f"wt={run['n_channels_wt']}, "
            f"kornia={run['n_channels_kornia']}, "
            f"fusion/backend=`{run['fusion_method']}`/`{run['backend']}`"
        )
    lines.append("")
    lines.append("## ARI Ranking")
    lines.append("")
    lines.append("| Rank | Variant | ari_selected |")
    lines.append("| --- | --- | ---: |")
    for row in report["rankings"]["ari_selected"]:
        lines.append(f"| {row['rank']} | {row['label']} | {_fmt(row['value'])} |")
    lines.append("")
    lines.append("## Validation Metrics")
    lines.append("")
    lines.append("| Metric | Control 2ch | Body 2ch | Raw ALIKED Count | Raw ALIKED Ratio | Body ALIKED Count | Body ALIKED Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for metric in VAL_METRICS:
        lines.append(_metric_row(variants, "val", metric))
    lines.append("")
    lines.append("## Validation Deltas vs Control 2ch")
    lines.append("")
    lines.append("| Metric | Body 2ch | Raw ALIKED Count | Raw ALIKED Ratio | Body ALIKED Count | Body ALIKED Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for metric in VAL_METRICS:
        lines.append(_control_delta_row(variants, "val", metric))
    lines.append("")
    for matcher_label in MATCHER_PREFIXES:
        lines.append(f"## Pair Benchmark: {matcher_label}")
        lines.append("")
        lines.append("| Metric | Control 2ch | Body 2ch | Raw ALIKED Count | Raw ALIKED Ratio | Body ALIKED Count | Body ALIKED Ratio |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for metric in PAIR_METRICS:
            values = [
                variants[name]["pair_benchmark"][matcher_label]["metrics"].get(metric)
                for name in VARIANT_ORDER
            ]
            lines.append(
                f"| {metric} | "
                + " | ".join(_fmt(value) for value in values)
                + " |"
            )
        lines.append("")
    lines.append("## Test Cluster Profile")
    lines.append("")
    lines.append("| Metric | Control 2ch | Body 2ch | Raw ALIKED Count | Raw ALIKED Ratio | Body ALIKED Count | Body ALIKED Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for metric in TEST_METRICS:
        lines.append(_metric_row(variants, "test_cluster_profile", metric))
    lines.append("")
    lines.append("## Test Cluster Deltas vs Control 2ch")
    lines.append("")
    lines.append("| Metric | Body 2ch | Raw ALIKED Count | Raw ALIKED Ratio | Body ALIKED Count | Body ALIKED Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for metric in TEST_METRICS:
        if metric == "n_test":
            continue
        lines.append(_control_delta_row(variants, "test_cluster_profile", metric))
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    dirs = {
        "control_2ch": Path(args.control_2ch_dir).expanduser().resolve(),
        "body_2ch": Path(args.body_2ch_dir).expanduser().resolve(),
        "raw_aliked_count": Path(args.raw_aliked_count_dir).expanduser().resolve(),
        "raw_aliked_ratio": Path(args.raw_aliked_ratio_dir).expanduser().resolve(),
        "body_aliked_count": Path(args.body_aliked_count_dir).expanduser().resolve(),
        "body_aliked_ratio": Path(args.body_aliked_ratio_dir).expanduser().resolve(),
    }
    variants = {name: _extract_run(path, args.dataset) for name, path in dirs.items()}
    report = _build_report(variants, dirs, args.dataset)

    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else dirs["control_2ch"].parent / "comparison_squarepad_local_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else dirs["control_2ch"].parent / "comparison_squarepad_local_variants.md"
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
