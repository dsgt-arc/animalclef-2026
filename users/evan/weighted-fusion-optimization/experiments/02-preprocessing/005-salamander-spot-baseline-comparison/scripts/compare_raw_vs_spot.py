#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


VAL_METRICS = [
    "ari_selected",
    "pairwise_f1",
    "bcubed_f1",
    "pred_n_clusters",
    "pred_singleton_rate",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare raw-local control against spot-masked local run")
    p.add_argument("--raw-dir", type=str, required=True)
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


def _extract_run(run_dir: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(run_dir / "summary.json")
    ds = summary[dataset]
    val = ds.get("val", {}) or {}
    local = ds.get("local", {}) or {}
    return {
        "experiment_name": ds.get("experiment_name"),
        "fusion_method": ds.get("fusion_method_resolved", ds.get("fusion_method")),
        "backend": ds.get("backend"),
        "cluster_params": ds.get("cluster_params", {}),
        "local": local,
        "n_channels_wt": ds.get("n_channels_wt"),
        "n_channels_kornia": ds.get("n_channels_kornia"),
        "val": {k: val.get(k) for k in VAL_METRICS + ["components_threshold"]},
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


def _build_markdown(report: dict[str, Any]) -> str:
    raw = report["raw_local"]
    spot = report["spot_masked"]
    delta = report["delta_spot_minus_raw"]

    lines: list[str] = []
    lines.append(f"# Raw Local vs Spot-Masked Local: {report['dataset']}")
    lines.append("")
    lines.append(f"Raw dir: `{report['raw_dir']}`")
    lines.append(f"Spot dir: `{report['spot_dir']}`")
    lines.append("")
    lines.append("## Run Summary")
    lines.append("")
    lines.append(f"- Raw experiment: `{raw['experiment_name']}`")
    lines.append(f"- Spot experiment: `{spot['experiment_name']}`")
    lines.append(f"- Shared fusion/backend: raw=`{raw['fusion_method']}`/`{raw['backend']}`, spot=`{spot['fusion_method']}`/`{spot['backend']}`")
    lines.append(f"- Spot masking applied in spot run: `{((spot['local'].get('salamander_spot') or {}).get('applied'))}`")
    lines.append(f"- Spot masking applied in raw run: `{((raw['local'].get('salamander_spot') or {}).get('applied'))}`")
    lines.append("")
    lines.append("## Validation Metrics")
    lines.append("")
    lines.append("| Metric | Raw | Spot | Spot-Raw |")
    lines.append("| --- | ---: | ---: | ---: |")
    for metric in VAL_METRICS:
        lines.append(
            f"| {metric} | {_fmt(raw['val'].get(metric))} | {_fmt(spot['val'].get(metric))} | {_fmt(delta['val'].get(metric))} |"
        )
    lines.append("")
    lines.append("## Test Cluster Profile")
    lines.append("")
    lines.append("| Metric | Raw | Spot | Spot-Raw |")
    lines.append("| --- | ---: | ---: | ---: |")
    for metric in [
        "n_test",
        "n_clusters_test",
        "n_singletons_test",
        "singleton_rate_test",
        "max_cluster_size_test",
        "largest_cluster_share_test",
    ]:
        lines.append(
            f"| {metric} | {_fmt(raw['test_cluster_profile'].get(metric))} | {_fmt(spot['test_cluster_profile'].get(metric))} | {_fmt((delta['test_cluster_profile'] or {}).get(metric))} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    spot_dir = Path(args.spot_dir).expanduser().resolve()
    dataset = str(args.dataset)

    raw = _extract_run(raw_dir, dataset)
    spot = _extract_run(spot_dir, dataset)
    report = {
        "dataset": dataset,
        "raw_dir": str(raw_dir),
        "spot_dir": str(spot_dir),
        "raw_local": raw,
        "spot_masked": spot,
        "delta_spot_minus_raw": {
            "val": {metric: _delta(spot["val"].get(metric), raw["val"].get(metric)) for metric in VAL_METRICS},
            "test_cluster_profile": {
                key: _delta(spot["test_cluster_profile"].get(key), raw["test_cluster_profile"].get(key))
                for key in [
                    "n_clusters_test",
                    "n_singletons_test",
                    "singleton_rate_test",
                    "max_cluster_size_test",
                    "largest_cluster_share_test",
                ]
            },
        },
    }

    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else spot_dir.parent / "comparison_spot_vs_raw.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else spot_dir.parent / "comparison_spot_vs_raw.md"
    )
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_md.write_text(_build_markdown(report), encoding="utf-8")
    print(json.dumps({"output_json": str(output_json), "output_md": str(output_md)}, indent=2))


if __name__ == "__main__":
    main()
