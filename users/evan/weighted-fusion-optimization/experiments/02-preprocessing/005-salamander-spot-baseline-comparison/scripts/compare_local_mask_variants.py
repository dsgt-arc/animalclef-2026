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

MATCHER_PREFIXES = {
    "global": "global",
    "wt_aliked_lg": "wt_aliked_lg",
    "kornia_keynet_adalam": "kornia_keynet_adalam",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare raw/body/spot local-mask experiment variants")
    p.add_argument("--raw-dir", type=str, required=True)
    p.add_argument("--body-dir", type=str, required=True)
    p.add_argument("--spot-dir", type=str, required=True)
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
        "cluster_params": ds.get("cluster_params", {}),
        "local_mask_mode": spot_local.get("local_mask_mode"),
        "spot_applied": spot_local.get("applied"),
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


def _build_report(raw: dict[str, Any], body: dict[str, Any], spot: dict[str, Any], *, dataset: str, raw_dir: Path, body_dir: Path, spot_dir: Path) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "raw_dir": str(raw_dir),
        "body_dir": str(body_dir),
        "spot_dir": str(spot_dir),
        "raw_local": raw,
        "body_masked": body,
        "spot_masked": spot,
        "delta_body_minus_raw": {
            "val": {metric: _delta(body["val"].get(metric), raw["val"].get(metric)) for metric in VAL_METRICS},
            "test_cluster_profile": {
                metric: _delta(body["test_cluster_profile"].get(metric), raw["test_cluster_profile"].get(metric))
                for metric in TEST_METRICS
                if metric != "n_test"
            },
        },
        "delta_spot_minus_raw": {
            "val": {metric: _delta(spot["val"].get(metric), raw["val"].get(metric)) for metric in VAL_METRICS},
            "test_cluster_profile": {
                metric: _delta(spot["test_cluster_profile"].get(metric), raw["test_cluster_profile"].get(metric))
                for metric in TEST_METRICS
                if metric != "n_test"
            },
        },
    }


def _matcher_table_lines(report: dict[str, Any], matcher_label: str) -> list[str]:
    raw = report["raw_local"]["pair_benchmark"][matcher_label]
    body = report["body_masked"]["pair_benchmark"][matcher_label]
    spot = report["spot_masked"]["pair_benchmark"][matcher_label]
    raw_metrics = raw["metrics"]
    body_metrics = body["metrics"]
    spot_metrics = spot["metrics"]

    lines = [
        f"## Pair Benchmark: {matcher_label}",
        "",
        f"- Raw matcher key: `{raw['matcher_key']}`",
        f"- Body matcher key: `{body['matcher_key']}`",
        f"- Spot matcher key: `{spot['matcher_key']}`",
        "",
        "| Metric | Raw | Body | Spot | Body-Raw | Spot-Raw |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for metric in PAIR_METRICS:
        raw_value = raw_metrics.get(metric)
        body_value = body_metrics.get(metric)
        spot_value = spot_metrics.get(metric)
        lines.append(
            f"| {metric} | {_fmt(raw_value)} | {_fmt(body_value)} | {_fmt(spot_value)} | "
            f"{_fmt(_delta(body_value, raw_value))} | {_fmt(_delta(spot_value, raw_value))} |"
        )
    lines.append("")
    return lines


def _build_markdown(report: dict[str, Any]) -> str:
    raw = report["raw_local"]
    body = report["body_masked"]
    spot = report["spot_masked"]

    lines: list[str] = []
    lines.append(f"# Local Mask Variant Comparison: {report['dataset']}")
    lines.append("")
    lines.append(f"Raw dir: `{report['raw_dir']}`")
    lines.append(f"Body dir: `{report['body_dir']}`")
    lines.append(f"Spot dir: `{report['spot_dir']}`")
    lines.append("")
    lines.append("## Run Summary")
    lines.append("")
    lines.append(f"- Raw experiment: `{raw['experiment_name']}`")
    lines.append(f"- Body experiment: `{body['experiment_name']}`")
    lines.append(f"- Spot experiment: `{spot['experiment_name']}`")
    lines.append(
        f"- Shared fusion/backend: raw=`{raw['fusion_method']}`/`{raw['backend']}`, "
        f"body=`{body['fusion_method']}`/`{body['backend']}`, "
        f"spot=`{spot['fusion_method']}`/`{spot['backend']}`"
    )
    lines.append(f"- Raw local mask mode: `{raw['local_mask_mode']}`")
    lines.append(f"- Body local mask mode: `{body['local_mask_mode']}`")
    lines.append(f"- Spot local mask mode: `{spot['local_mask_mode']}`")
    lines.append("")
    lines.append("## Validation Metrics")
    lines.append("")
    lines.append("| Metric | Raw | Body | Spot | Body-Raw | Spot-Raw |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for metric in VAL_METRICS:
        raw_value = raw["val"].get(metric)
        body_value = body["val"].get(metric)
        spot_value = spot["val"].get(metric)
        lines.append(
            f"| {metric} | {_fmt(raw_value)} | {_fmt(body_value)} | {_fmt(spot_value)} | "
            f"{_fmt(_delta(body_value, raw_value))} | {_fmt(_delta(spot_value, raw_value))} |"
        )
    lines.append("")
    lines.extend(_matcher_table_lines(report, "global"))
    lines.extend(_matcher_table_lines(report, "wt_aliked_lg"))
    lines.extend(_matcher_table_lines(report, "kornia_keynet_adalam"))
    lines.append("## Test Cluster Profile")
    lines.append("")
    lines.append("| Metric | Raw | Body | Spot | Body-Raw | Spot-Raw |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for metric in TEST_METRICS:
        raw_value = raw["test_cluster_profile"].get(metric)
        body_value = body["test_cluster_profile"].get(metric)
        spot_value = spot["test_cluster_profile"].get(metric)
        lines.append(
            f"| {metric} | {_fmt(raw_value)} | {_fmt(body_value)} | {_fmt(spot_value)} | "
            f"{_fmt(_delta(body_value, raw_value))} | {_fmt(_delta(spot_value, raw_value))} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    body_dir = Path(args.body_dir).expanduser().resolve()
    spot_dir = Path(args.spot_dir).expanduser().resolve()
    dataset = str(args.dataset)

    raw = _extract_run(raw_dir, dataset)
    body = _extract_run(body_dir, dataset)
    spot = _extract_run(spot_dir, dataset)
    report = _build_report(
        raw,
        body,
        spot,
        dataset=dataset,
        raw_dir=raw_dir,
        body_dir=body_dir,
        spot_dir=spot_dir,
    )

    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else raw_dir.parent / "comparison_local_mask_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else raw_dir.parent / "comparison_local_mask_variants.md"
    )
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_md.write_text(_build_markdown(report), encoding="utf-8")
    print(json.dumps({"output_json": str(output_json), "output_md": str(output_md)}, indent=2))


if __name__ == "__main__":
    main()
