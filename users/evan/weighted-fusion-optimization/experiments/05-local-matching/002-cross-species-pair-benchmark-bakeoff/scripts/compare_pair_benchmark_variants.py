#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


LOCAL_METRICS = [
    "n_pairs",
    "n_finite_scores",
    "finite_score_rate",
    "roc_auc",
    "pr_auc",
    "matcher_runtime_seconds",
    "matcher_runtime_seconds_per_pair",
    "score_mean_pos",
    "score_mean_neg",
]
GLOBAL_CHECK_METRICS = [
    "n_pairs",
    "n_finite_scores",
    "finite_score_rate",
    "roc_auc",
    "pr_auc",
    "score_mean_pos",
    "score_mean_neg",
]
GLOBAL_FLOAT_TOL = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare MAT-01 single-channel pair-benchmark variants")
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="Variant spec in the form channel_name=/path/to/pair_benchmark_run_dir",
    )
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--stage", type=str, default="fast")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_variant(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Variant spec must be name=path, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    return name, Path(raw_path).expanduser().resolve()


def _load_pair_npz(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        pair_i = np.asarray(data["pair_i"], dtype=np.int32).reshape(-1)
        pair_j = np.asarray(data["pair_j"], dtype=np.int32).reshape(-1)
        pair_label = np.asarray(data["pair_label"], dtype=np.int8).reshape(-1)
        meta_text = str(np.asarray(data["metadata_json"]).item()) if "metadata_json" in data else "{}"
    pairs = np.stack([pair_i, pair_j], axis=1)
    metadata = json.loads(meta_text) if meta_text else {}
    return pairs, pair_label, metadata


def _float_delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)


def _find_single_local_metric(metrics: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    local_keys = [key for key in sorted(metrics.keys()) if key != "global"]
    if len(local_keys) != 1:
        raise RuntimeError(
            "Expected exactly one non-global matcher metric in a MAT-01 single-channel run, "
            f"got {local_keys}"
        )
    key = local_keys[0]
    value = metrics.get(key)
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected matcher metrics mapping for {key!r}, got {type(value).__name__}")
    return key, value


def _rank(rows: list[dict[str, Any]], metric: str, *, reverse: bool) -> list[dict[str, Any]]:
    sortable = []
    for row in rows:
        value = row["local_metrics"].get(metric)
        if value is None and metric == "score_separation":
            value = row["derived"].get(metric)
        if value is None:
            continue
        sortable.append((row["name"], float(value)))
    sortable.sort(key=lambda item: item[1], reverse=reverse)
    return [{"rank": idx + 1, "name": name, "value": value} for idx, (name, value) in enumerate(sortable)]


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _assert_pair_consistency(rows: list[dict[str, Any]]) -> None:
    ref = rows[0]
    ref_pairs = ref["_pairs"]
    ref_labels = ref["_labels"]
    for row in rows[1:]:
        if not np.array_equal(ref_pairs, row["_pairs"]):
            raise RuntimeError(
                f"Pair benchmark pair indices differ between {ref['name']} and {row['name']}; "
                "do not compare these runs."
            )
        if not np.array_equal(ref_labels, row["_labels"]):
            raise RuntimeError(
                f"Pair benchmark labels differ between {ref['name']} and {row['name']}; "
                "do not compare these runs."
            )


def _assert_global_consistency(rows: list[dict[str, Any]]) -> None:
    ref = rows[0]
    ref_global = ref["global_metrics"]
    for row in rows[1:]:
        for metric in GLOBAL_CHECK_METRICS:
            ref_value = ref_global.get(metric)
            cur_value = row["global_metrics"].get(metric)
            if ref_value is None and cur_value is None:
                continue
            if ref_value is None or cur_value is None:
                raise RuntimeError(
                    f"Global metric {metric!r} mismatch between {ref['name']} and {row['name']}: "
                    f"{ref_value!r} vs {cur_value!r}"
                )
            if abs(float(ref_value) - float(cur_value)) > GLOBAL_FLOAT_TOL:
                raise RuntimeError(
                    f"Global metric {metric!r} differs between {ref['name']} and {row['name']}: "
                    f"{ref_value} vs {cur_value}"
                )


def _extract_variant(name: str, run_dir: Path, dataset: str) -> dict[str, Any]:
    summary_path = run_dir / "pair_benchmark_summary.json"
    metrics_path = run_dir / dataset / "pair_benchmark_metrics.json"
    pairs_path = run_dir / dataset / "pair_benchmark.npz"

    summary = _load_json(summary_path)
    if dataset not in summary:
        raise KeyError(f"{summary_path} does not contain dataset {dataset!r}")
    summary_ds = summary[dataset]
    metrics = _load_json(metrics_path)
    if "global" not in metrics:
        raise RuntimeError(f"{metrics_path} does not contain required 'global' metrics")

    local_metric_key, local_metrics = _find_single_local_metric(metrics)
    if not (local_metric_key == name or local_metric_key.startswith(f"{name}_")):
        raise RuntimeError(
            f"Local matcher metric key {local_metric_key!r} does not match expected variant name {name!r}"
        )
    runtime_per_pair = local_metrics.get("matcher_runtime_seconds_per_pair")
    if runtime_per_pair is None:
        raise RuntimeError(
            f"{metrics_path} is missing exact matcher_runtime_seconds_per_pair for {local_metric_key!r}"
        )

    pairs, labels, pair_meta = _load_pair_npz(pairs_path)
    if int(summary_ds.get("n_pairs", -1)) != int(pairs.shape[0]):
        raise RuntimeError(
            f"Summary pair count mismatch for {name!r}: summary={summary_ds.get('n_pairs')} "
            f"npz={pairs.shape[0]}"
        )
    if int(local_metrics.get("n_pairs", -1)) != int(pairs.shape[0]):
        raise RuntimeError(
            f"Metric pair count mismatch for {name!r}: metrics={local_metrics.get('n_pairs')} "
            f"npz={pairs.shape[0]}"
        )

    return {
        "name": name,
        "run_dir": str(run_dir),
        "local_metric_key": local_metric_key,
        "summary": {
            "n_images": summary_ds.get("n_images"),
            "n_identities": summary_ds.get("n_identities"),
            "n_pairs": summary_ds.get("n_pairs"),
            "matchers": summary_ds.get("matchers"),
            "local_runtime_reporting": summary_ds.get("local_runtime_reporting"),
            "retrieval": summary_ds.get("retrieval"),
            "pair_meta": summary_ds.get("pair_meta"),
        },
        "global_metrics": {metric: metrics["global"].get(metric) for metric in GLOBAL_CHECK_METRICS},
        "local_metrics": {metric: local_metrics.get(metric) for metric in LOCAL_METRICS},
        "derived": {
            "score_separation": _float_delta(
                local_metrics.get("score_mean_pos"),
                local_metrics.get("score_mean_neg"),
            )
        },
        "_pairs": pairs,
        "_labels": labels,
        "_pair_meta_npz": pair_meta,
    }


def _build_report(rows: list[dict[str, Any]], dataset: str, stage: str, top_k: int) -> dict[str, Any]:
    _assert_pair_consistency(rows)
    _assert_global_consistency(rows)

    cleaned_rows = []
    for row in rows:
        cleaned = dict(row)
        cleaned.pop("_pairs", None)
        cleaned.pop("_labels", None)
        cleaned.pop("_pair_meta_npz", None)
        cleaned_rows.append(cleaned)

    pr_ranking = _rank(cleaned_rows, "pr_auc", reverse=True)
    top_k_names = [item["name"] for item in pr_ranking[:top_k]]
    return {
        "dataset": dataset,
        "stage": stage,
        "n_variants": len(cleaned_rows),
        "global_reference": cleaned_rows[0]["global_metrics"],
        "pair_meta_reference": cleaned_rows[0]["summary"]["pair_meta"],
        "variants": cleaned_rows,
        "rankings": {
            "pr_auc": pr_ranking,
            "roc_auc": _rank(cleaned_rows, "roc_auc", reverse=True),
            "score_separation": _rank(cleaned_rows, "score_separation", reverse=True),
            "matcher_runtime_seconds_per_pair": _rank(
                cleaned_rows,
                "matcher_runtime_seconds_per_pair",
                reverse=False,
            ),
        },
        "promotion_shortlist": {
            "top_k": int(top_k),
            "top_k_by_pr_auc": top_k_names,
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lines = [f"# MAT-01 Pair Benchmark Comparison: {report['dataset']} ({report['stage']})", ""]
    lines.append("## Global Reference")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | ---: |")
    for metric in GLOBAL_CHECK_METRICS:
        lines.append(f"| {metric} | {_fmt(report['global_reference'].get(metric))} |")
    lines.append("")
    lines.append("## Local Ranking")
    lines.append("")
    lines.append("| Variant | Matcher Key | PR-AUC | ROC-AUC | Separation | Finite Score Rate | Runtime / Pair |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    pr_values = {item["name"]: item["value"] for item in report["rankings"]["pr_auc"]}
    for row in report["variants"]:
        local = row["local_metrics"]
        lines.append(
            f"| {row['name']} | {row['local_metric_key']} | {_fmt(pr_values.get(row['name']))} | "
            f"{_fmt(local.get('roc_auc'))} | {_fmt(row['derived'].get('score_separation'))} | "
            f"{_fmt(local.get('finite_score_rate'))} | {_fmt(local.get('matcher_runtime_seconds_per_pair'))} |"
        )
    lines.append("")
    lines.append("## Promotion Shortlist")
    lines.append("")
    lines.append(
        f"- Top-{report['promotion_shortlist']['top_k']} by PR-AUC: "
        f"`{', '.join(report['promotion_shortlist']['top_k_by_pr_auc'])}`"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = []
    for spec in args.variant:
        name, run_dir = _resolve_variant(spec)
        rows.append(_extract_variant(name, run_dir, args.dataset))

    report = _build_report(rows, args.dataset, args.stage, args.top_k)

    default_parent = Path(args.variant[0].split("=", 1)[1]).expanduser().resolve().parent
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else default_parent / f"{args.dataset}-{args.stage}-comparison.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else default_parent / f"{args.dataset}-{args.stage}-comparison.md"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(_build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "stage": args.stage,
                "output_json": str(output_json),
                "output_md": str(output_md),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
