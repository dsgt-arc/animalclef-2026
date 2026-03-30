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

PAIR_DELTA_METRICS = [
    "roc_auc",
    "pr_auc",
    "finite_score_rate",
]

VARIANT_ORDER = ["raw_count", "raw_ratio", "body_count", "body_ratio"]
MATCHER_PREFIXES = {
    "global": "global",
    "wt_aliked_lg": "wt_aliked_lg",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare ALIKED raw/body x count/ratio experiment variants")
    p.add_argument("--raw-count-dir", type=str, required=True)
    p.add_argument("--raw-ratio-dir", type=str, required=True)
    p.add_argument("--body-count-dir", type=str, required=True)
    p.add_argument("--body-ratio-dir", type=str, required=True)
    p.add_argument("--dataset", type=str, default="SalamanderID2025")
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--output-md", type=str, default=None)
    return p.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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
        "local_mask_mode": spot_local.get("local_mask_mode"),
        "spot_applied": spot_local.get("applied"),
        "match_score_mode": local.get("match_score_mode"),
        "n_channels_wt": ds.get("n_channels_wt"),
        "n_channels_kornia": ds.get("n_channels_kornia"),
        "val": {k: val.get(k) for k in VAL_METRICS + ["components_threshold"]},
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


def _metric_table_lines(title: str, variants: dict[str, dict[str, Any]], key: str, metrics: list[str]) -> list[str]:
    lines = [f"## {title}", "", "| Metric | Raw Count | Raw Ratio | Body Count | Body Ratio |", "| --- | ---: | ---: | ---: | ---: |"]
    for metric in metrics:
        values = [variants[name][key].get(metric) for name in VARIANT_ORDER]
        lines.append(
            f"| {metric} | {_fmt(values[0])} | {_fmt(values[1])} | {_fmt(values[2])} | {_fmt(values[3])} |"
        )
    lines.append("")
    return lines


def _delta_table_lines(title: str, values_by_variant: dict[str, dict[str, Any]], key: str, metrics: list[str]) -> list[str]:
    lines = [f"## {title}", "", "| Metric | Raw Ratio - Raw Count | Body Ratio - Body Count | Body Count - Raw Count | Body Ratio - Raw Ratio |", "| --- | ---: | ---: | ---: | ---: |"]
    for metric in metrics:
        raw_count = values_by_variant["raw_count"][key].get(metric)
        raw_ratio = values_by_variant["raw_ratio"][key].get(metric)
        body_count = values_by_variant["body_count"][key].get(metric)
        body_ratio = values_by_variant["body_ratio"][key].get(metric)
        lines.append(
            f"| {metric} | {_fmt(_delta(raw_ratio, raw_count))} | {_fmt(_delta(body_ratio, body_count))} | "
            f"{_fmt(_delta(body_count, raw_count))} | {_fmt(_delta(body_ratio, raw_ratio))} |"
        )
    lines.append("")
    return lines


def _matcher_table_lines(variants: dict[str, dict[str, Any]], matcher_label: str) -> list[str]:
    lines = [f"## Pair Benchmark: {matcher_label}", ""]
    for variant_name in VARIANT_ORDER:
        matcher_key = variants[variant_name]["pair_benchmark"][matcher_label]["matcher_key"]
        lines.append(f"- {variant_name.replace('_', '-')} matcher key: `{matcher_key}`")
    lines.extend([
        "",
        "| Metric | Raw Count | Raw Ratio | Body Count | Body Ratio |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for metric in PAIR_METRICS:
        values = [variants[name]["pair_benchmark"][matcher_label]["metrics"].get(metric) for name in VARIANT_ORDER]
        lines.append(
            f"| {metric} | {_fmt(values[0])} | {_fmt(values[1])} | {_fmt(values[2])} | {_fmt(values[3])} |"
        )
    lines.extend(
        [
            "",
            "Score means are shown for within-variant context only; delta tables below are limited to comparable rank-based metrics.",
            "",
        ]
    )
    lines.extend(
        _delta_table_lines(
            f"{matcher_label} Deltas",
            {
                name: {"metrics": variants[name]["pair_benchmark"][matcher_label]["metrics"]}
                for name in VARIANT_ORDER
            },
            "metrics",
            PAIR_DELTA_METRICS,
        )
    )
    return lines


def _build_report(variants: dict[str, dict[str, Any]], *, dataset: str, dirs: dict[str, Path]) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "variant_dirs": {key: str(path) for key, path in dirs.items()},
        "variants": variants,
        "delta_ratio_minus_count": {
            "raw": {
                "val": {
                    metric: _delta(
                        variants["raw_ratio"]["val"].get(metric),
                        variants["raw_count"]["val"].get(metric),
                    )
                    for metric in VAL_METRICS
                },
                "pair_benchmark": {
                    metric: _delta(
                        variants["raw_ratio"]["pair_benchmark"]["wt_aliked_lg"]["metrics"].get(metric),
                        variants["raw_count"]["pair_benchmark"]["wt_aliked_lg"]["metrics"].get(metric),
                    )
                    for metric in PAIR_DELTA_METRICS
                },
            },
            "body": {
                "val": {
                    metric: _delta(
                        variants["body_ratio"]["val"].get(metric),
                        variants["body_count"]["val"].get(metric),
                    )
                    for metric in VAL_METRICS
                },
                "pair_benchmark": {
                    metric: _delta(
                        variants["body_ratio"]["pair_benchmark"]["wt_aliked_lg"]["metrics"].get(metric),
                        variants["body_count"]["pair_benchmark"]["wt_aliked_lg"]["metrics"].get(metric),
                    )
                    for metric in PAIR_DELTA_METRICS
                },
            },
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    variants = report["variants"]
    dirs = report["variant_dirs"]

    lines = [f"# ALIKED Body Score Variant Comparison: {report['dataset']}", ""]
    for variant_name in VARIANT_ORDER:
        lines.append(f"{variant_name.replace('_', '-')} dir: `{dirs[variant_name]}`")
    lines.extend(["", "## Run Summary", ""])
    for variant_name in VARIANT_ORDER:
        run = variants[variant_name]
        lines.append(
            f"- {variant_name.replace('_', '-')}: "
            f"experiment=`{run['experiment_name']}`, "
            f"mask=`{run['local_mask_mode']}`, "
            f"score=`{run['match_score_mode']}`, "
            f"fusion/backend=`{run['fusion_method']}`/`{run['backend']}`"
        )
    lines.extend(
        [
            "",
            "Pair-benchmark note: `score_mean_pos` and `score_mean_neg` are scale-dependent across `matches` and `match_ratio`, so cross-mode deltas are omitted.",
            "",
        ]
    )
    lines.extend(_metric_table_lines("Validation Metrics", variants, "val", VAL_METRICS))
    lines.extend(_delta_table_lines("Validation Deltas", variants, "val", VAL_METRICS))
    lines.extend(_matcher_table_lines(variants, "global"))
    lines.extend(_matcher_table_lines(variants, "wt_aliked_lg"))
    lines.extend(_metric_table_lines("Test Cluster Profile", variants, "test_cluster_profile", TEST_METRICS))
    lines.extend(_delta_table_lines("Test Cluster Deltas", variants, "test_cluster_profile", TEST_METRICS))
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    dirs = {
        "raw_count": Path(args.raw_count_dir).expanduser().resolve(),
        "raw_ratio": Path(args.raw_ratio_dir).expanduser().resolve(),
        "body_count": Path(args.body_count_dir).expanduser().resolve(),
        "body_ratio": Path(args.body_ratio_dir).expanduser().resolve(),
    }
    variants = {name: _extract_run(path, args.dataset) for name, path in dirs.items()}
    report = _build_report(variants, dataset=args.dataset, dirs=dirs)
    md = _build_markdown(report)

    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else dirs["body_ratio"].parent / "comparison_aliked_body_score_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else dirs["body_ratio"].parent / "comparison_aliked_body_score_variants.md"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(md, encoding="utf-8")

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
