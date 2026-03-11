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
    p = argparse.ArgumentParser(description="Compare Salamander run against A0 baseline")
    p.add_argument("--baseline-dir", type=str, required=True)
    p.add_argument("--candidate-dir", type=str, required=True)
    p.add_argument("--dataset", type=str, default="SalamanderID2025")
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--output-md", type=str, default=None)
    return p.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _cluster_profile(path: Path) -> dict[str, float | int]:
    df = pd.read_csv(path)
    if "cluster" not in df.columns:
        raise ValueError(f"Expected 'cluster' column in {path}")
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
    if dataset not in summary:
        raise KeyError(f"Dataset '{dataset}' not found in {run_dir / 'summary.json'}")
    ds = summary[dataset]
    val = ds.get("val", {}) or {}
    graph_diag = ds.get("graph_diagnostics", {}) or {}
    local = ds.get("local", {}) or {}
    return {
        "experiment_name": ds.get("experiment_name"),
        "backend": ds.get("backend"),
        "fusion_method": ds.get("fusion_method_resolved", ds.get("fusion_method")),
        "cluster_params": ds.get("cluster_params", {}),
        "retrieval": ds.get("retrieval", {}),
        "pair_counts": ds.get("pair_counts", {}),
        "n_channels_wt": ds.get("n_channels_wt"),
        "n_channels_kornia": ds.get("n_channels_kornia"),
        "local": local,
        "val": {k: val.get(k) for k in VAL_METRICS + ["components_threshold", "nested_eval_size", "nested_fit_size"]},
        "val_graph": {
            "cross_identity_edge_rate_after_prune": ((graph_diag.get("val") or {}).get("cross_identity_edge_rate_after_prune")),
            "mean_degree_after_prune": ((graph_diag.get("val") or {}).get("mean_degree_after_prune")),
        },
        "test_graph": {
            "mean_degree_after_prune": ((graph_diag.get("test") or {}).get("mean_degree_after_prune")),
        },
        "test_cluster_profile": _cluster_profile(run_dir / dataset / "clusters.csv"),
    }


def _delta(candidate: Any, baseline: Any) -> float | None:
    if candidate is None or baseline is None:
        return None
    try:
        return float(candidate) - float(baseline)
    except Exception:
        return None


def _comparison_payload(baseline: dict[str, Any], candidate: dict[str, Any], *, baseline_dir: Path, candidate_dir: Path, dataset: str) -> dict[str, Any]:
    val_delta = {metric: _delta(candidate["val"].get(metric), baseline["val"].get(metric)) for metric in VAL_METRICS}
    test_delta = {
        key: _delta(candidate["test_cluster_profile"].get(key), baseline["test_cluster_profile"].get(key))
        for key in [
            "n_clusters_test",
            "n_singletons_test",
            "singleton_rate_test",
            "max_cluster_size_test",
            "largest_cluster_share_test",
        ]
    }
    return {
        "dataset": dataset,
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "baseline": baseline,
        "candidate": candidate,
        "delta_candidate_minus_baseline": {
            "val": val_delta,
            "test_cluster_profile": test_delta,
            "val_cross_identity_edge_rate_after_prune": _delta(
                candidate["val_graph"].get("cross_identity_edge_rate_after_prune"),
                baseline["val_graph"].get("cross_identity_edge_rate_after_prune"),
            ),
        },
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _build_markdown(report: dict[str, Any]) -> str:
    baseline = report["baseline"]
    candidate = report["candidate"]
    delta = report["delta_candidate_minus_baseline"]

    lines: list[str] = []
    lines.append(f"# Salamander Spot vs Baseline: {report['dataset']}")
    lines.append("")
    lines.append(f"Baseline dir: `{report['baseline_dir']}`")
    lines.append(f"Candidate dir: `{report['candidate_dir']}`")
    lines.append("")
    lines.append("## Run Summary")
    lines.append("")
    lines.append(f"- Baseline experiment: `{baseline['experiment_name']}`")
    lines.append(f"- Candidate experiment: `{candidate['experiment_name']}`")
    lines.append(f"- Baseline fusion/backend: `{baseline['fusion_method']}` / `{baseline['backend']}`")
    lines.append(f"- Candidate fusion/backend: `{candidate['fusion_method']}` / `{candidate['backend']}`")
    lines.append(f"- Candidate local channels: wt={candidate['n_channels_wt']} kornia={candidate['n_channels_kornia']}")
    lines.append(f"- Candidate salamander spot applied: `{((candidate['local'].get('salamander_spot') or {}).get('applied'))}`")
    lines.append(f"- Candidate local mask mode: `{((candidate['local'].get('salamander_spot') or {}).get('local_mask_mode'))}`")
    lines.append("")
    lines.append("## Validation Metrics")
    lines.append("")
    lines.append("| Metric | Baseline | Candidate | Delta |")
    lines.append("| --- | ---: | ---: | ---: |")
    for metric in VAL_METRICS:
        lines.append(
            f"| {metric} | {_fmt(baseline['val'].get(metric))} | {_fmt(candidate['val'].get(metric))} | {_fmt(delta['val'].get(metric))} |"
        )
    lines.append(
        f"| val_cross_identity_edge_rate_after_prune | {_fmt(baseline['val_graph'].get('cross_identity_edge_rate_after_prune'))} | {_fmt(candidate['val_graph'].get('cross_identity_edge_rate_after_prune'))} | {_fmt(delta.get('val_cross_identity_edge_rate_after_prune'))} |"
    )
    lines.append("")
    lines.append("## Test Cluster Profile")
    lines.append("")
    lines.append("| Metric | Baseline | Candidate | Delta |")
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
            f"| {metric} | {_fmt(baseline['test_cluster_profile'].get(metric))} | {_fmt(candidate['test_cluster_profile'].get(metric))} | {_fmt((delta['test_cluster_profile'] or {}).get(metric))} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    baseline_dir = Path(args.baseline_dir).expanduser().resolve()
    candidate_dir = Path(args.candidate_dir).expanduser().resolve()
    dataset = str(args.dataset)

    baseline = _extract_run(baseline_dir, dataset)
    candidate = _extract_run(candidate_dir, dataset)
    report = _comparison_payload(
        baseline,
        candidate,
        baseline_dir=baseline_dir,
        candidate_dir=candidate_dir,
        dataset=dataset,
    )

    output_json = Path(args.output_json).expanduser().resolve() if args.output_json else candidate_dir / "comparison_vs_001-baseline-megadescriptor.json"
    output_md = Path(args.output_md).expanduser().resolve() if args.output_md else candidate_dir / "comparison_vs_001-baseline-megadescriptor.md"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_md.write_text(_build_markdown(report), encoding="utf-8")
    print(json.dumps({"output_json": str(output_json), "output_md": str(output_md)}, indent=2))


if __name__ == "__main__":
    main()
