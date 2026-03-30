#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd


VAL_METRICS = [
    "ari_selected",
    "pairwise_f1",
    "bcubed_f1",
    "pred_n_clusters",
    "pred_singleton_rate",
]

TEST_METRICS = [
    "n_clusters_test",
    "n_singletons_test",
    "singleton_rate_test",
    "max_cluster_size_test",
    "largest_cluster_share_test",
]

TIE_EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare cross-validation summaries across experiment variants"
    )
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
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_variant(spec: str) -> tuple[str, Path, Path]:
    if "=" not in spec:
        raise ValueError(f"Variant spec must be name=path, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    path = Path(raw_path).expanduser().resolve()
    if path.is_dir():
        return name, path / "cv_summary.json", path
    return name, path, path.parent


def _resolve_fold_dir(raw_path: str, root_dir: Path) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path

    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    root_candidate = (root_dir / path).resolve()
    if root_candidate.exists():
        return root_candidate

    return cwd_candidate


def _cluster_profile(path: Path) -> dict[str, float | int | None]:
    empty = {
        "n_clusters_test": None,
        "n_singletons_test": None,
        "singleton_rate_test": None,
        "max_cluster_size_test": None,
        "largest_cluster_share_test": None,
    }
    if not path.exists():
        return empty
    df = pd.read_csv(path)
    if "cluster" not in df.columns:
        return empty
    counts = df["cluster"].astype(str).value_counts()
    n_test = int(len(df))
    n_clusters = int(counts.shape[0])
    n_singletons = int((counts == 1).sum())
    max_cluster_size = int(counts.max()) if not counts.empty else 0
    largest_cluster_share = float(max_cluster_size / max(1, n_test))
    return {
        "n_clusters_test": n_clusters,
        "n_singletons_test": n_singletons,
        "singleton_rate_test": float(n_singletons / max(1, n_clusters)),
        "max_cluster_size_test": max_cluster_size,
        "largest_cluster_share_test": largest_cluster_share,
    }


def _aggregate_numeric(values: list[Any]) -> dict[str, Any]:
    nums = [float(value) for value in values if value is not None]
    if not nums:
        return {}
    mean = sum(nums) / len(nums)
    if len(nums) > 1:
        variance = sum((value - mean) ** 2 for value in nums) / (len(nums) - 1)
        std = math.sqrt(max(0.0, variance))
    else:
        std = 0.0
    return {
        "mean": float(mean),
        "std": float(std),
        "min": float(min(nums)),
        "max": float(max(nums)),
        "median": float(median(nums)),
        "n": len(nums),
    }


def _aggregate_thresholds(values: list[Any]) -> dict[str, Any]:
    agg = _aggregate_numeric(values)
    if not agg:
        return {}
    unique_values = sorted({round(float(value), 12) for value in values if value is not None})
    agg["n_unique"] = len(unique_values)
    agg["unique_values"] = unique_values
    return agg


def _load_fold_result(
    fold_dir: Path,
    *,
    dataset: str,
    fallback_fold_index: int | None = None,
    elapsed_seconds: float | None = None,
) -> dict[str, Any] | None:
    summary_path = fold_dir / "summary.json"
    if not summary_path.exists():
        return None
    summary = _load_json(summary_path)
    ds = summary.get(dataset)
    if not isinstance(ds, dict):
        return None

    val = ds.get("val", {}) or {}
    split = ds.get("split", {}) or {}
    cluster_params = ds.get("cluster_params", {}) or {}

    fold_index_raw = split.get("cv_fold_index", fallback_fold_index)
    if fold_index_raw is None:
        return None

    return {
        "fold_index": int(fold_index_raw),
        "output_dir": str(fold_dir),
        "elapsed_seconds": float(elapsed_seconds) if elapsed_seconds is not None else None,
        "ari_selected": val.get("ari_selected"),
        "pairwise_f1": val.get("pairwise_f1"),
        "bcubed_f1": val.get("bcubed_f1"),
        "pred_n_clusters": val.get("pred_n_clusters"),
        "pred_singleton_rate": val.get("pred_singleton_rate"),
        "validation_selected_threshold": (
            val.get("components_threshold")
            if val.get("components_threshold") is not None
            else val.get("agglo_threshold")
        ),
        "deployment_threshold": cluster_params.get("threshold"),
        "test_cluster_profile": _cluster_profile(fold_dir / dataset / "clusters.csv"),
    }


def _load_fold_results(summary: dict[str, Any], root_dir: Path, dataset: str) -> list[dict[str, Any]]:
    folds_payload = summary.get("folds", []) or []
    fold_results: list[dict[str, Any]] = []

    if folds_payload:
        for fold_payload in folds_payload:
            fold_dir = _resolve_fold_dir(str(fold_payload.get("output_dir", "")), root_dir)
            fold_result = _load_fold_result(
                fold_dir,
                dataset=dataset,
                fallback_fold_index=fold_payload.get("fold_index"),
                elapsed_seconds=fold_payload.get("elapsed_seconds"),
            )
            if fold_result is not None:
                fold_results.append(fold_result)
    else:
        for fold_dir in sorted(root_dir.glob("fold_*")):
            fold_name = fold_dir.name
            try:
                fallback_fold_index = int(fold_name.split("_", 1)[1])
            except Exception:
                fallback_fold_index = None
            fold_result = _load_fold_result(
                fold_dir,
                dataset=dataset,
                fallback_fold_index=fallback_fold_index,
                elapsed_seconds=None,
            )
            if fold_result is not None:
                fold_results.append(fold_result)

    fold_results.sort(key=lambda item: int(item["fold_index"]))
    return fold_results


def _aggregate_test_profiles(fold_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for metric in TEST_METRICS:
        values = [fold["test_cluster_profile"].get(metric) for fold in fold_results]
        agg = _aggregate_numeric(values)
        if agg:
            out[metric] = agg
    return out


def _extract_variant(name: str, summary_path: Path, root_dir: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(summary_path)
    per_dataset = summary.get("per_dataset", {}) or {}
    dataset_summary = per_dataset.get(dataset, {}) or {}

    metrics: dict[str, dict[str, Any]] = {}
    for metric in VAL_METRICS:
        metric_summary = dataset_summary.get(metric, {}) or {}
        metrics[metric] = {
            "mean": metric_summary.get("mean"),
            "std": metric_summary.get("std"),
            "min": metric_summary.get("min"),
            "max": metric_summary.get("max"),
            "median": metric_summary.get("median"),
            "n": metric_summary.get("n"),
        }

    fold_results = _load_fold_results(summary, root_dir, dataset)
    validation_thresholds = [fold.get("validation_selected_threshold") for fold in fold_results]
    deployment_thresholds = [fold.get("deployment_threshold") for fold in fold_results]

    return {
        "name": name,
        "path": str(summary_path),
        "root_dir": str(root_dir),
        "dataset": dataset,
        "n_folds_with_data": dataset_summary.get("n_folds_with_data"),
        "metrics": metrics,
        "timing": (summary.get("overall", {}) or {}).get("timing", {}),
        "per_fold": fold_results,
        "threshold_summary": {
            "validation_selected_threshold": _aggregate_thresholds(validation_thresholds),
            "deployment_threshold": _aggregate_thresholds(deployment_thresholds),
        },
        "test_cluster_profile_summary": _aggregate_test_profiles(fold_results),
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


def _build_fold_outcomes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fold_lookup = {
        row["name"]: {
            int(fold["fold_index"]): fold
            for fold in row.get("per_fold", [])
        }
        for row in rows
    }

    all_fold_indices = sorted(
        {
            int(fold["fold_index"])
            for row in rows
            for fold in row.get("per_fold", [])
        }
    )

    fold_winner_counts = {row["name"]: 0 for row in rows}
    outright_winner_counts = {row["name"]: 0 for row in rows}
    outcomes: list[dict[str, Any]] = []

    for fold_index in all_fold_indices:
        scores: dict[str, float] = {}
        for row in rows:
            fold = fold_lookup[row["name"]].get(fold_index)
            if fold is None or fold.get("ari_selected") is None:
                continue
            scores[row["name"]] = float(fold["ari_selected"])

        if not scores:
            continue

        best_score = max(scores.values())
        winners = [
            name
            for name, value in scores.items()
            if abs(value - best_score) <= TIE_EPS
        ]
        for winner in winners:
            fold_winner_counts[winner] += 1
        if len(winners) == 1:
            outright_winner_counts[winners[0]] += 1

        outcomes.append(
            {
                "fold_index": fold_index,
                "best_ari_selected": best_score,
                "winners": winners,
                "scores": scores,
            }
        )

    return {
        "fold_indices": all_fold_indices,
        "fold_winner_counts": fold_winner_counts,
        "outright_winner_counts": outright_winner_counts,
        "outcomes": outcomes,
    }


def _decision_gate_inputs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = []
    for row in rows:
        mean_ari = row["metrics"]["ari_selected"]["mean"]
        if mean_ari is None:
            continue
        scored.append((row["name"], float(mean_ari)))
    if not scored:
        return {
            "best_mean_ari": None,
            "best_mean_ari_variants": [],
            "variants_within_0_005_of_best_mean_ari": [],
            "delta_vs_best_mean_ari": {},
        }

    best_mean_ari = max(value for _, value in scored)
    best_variants = [
        name
        for name, value in scored
        if abs(value - best_mean_ari) <= TIE_EPS
    ]
    deltas = {
        name: float(best_mean_ari - value)
        for name, value in scored
    }
    within_gate = [
        name
        for name, delta in deltas.items()
        if delta <= 0.005 + TIE_EPS
    ]
    return {
        "best_mean_ari": float(best_mean_ari),
        "best_mean_ari_variants": best_variants,
        "variants_within_0_005_of_best_mean_ari": within_gate,
        "delta_vs_best_mean_ari": deltas,
    }


def _build_report(rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    fold_outcomes = _build_fold_outcomes(rows)
    return {
        "dataset": dataset,
        "variants": rows,
        "rankings": {
            metric: _ranking(rows, metric)
            for metric in ("ari_selected", "pairwise_f1", "bcubed_f1")
        },
        "fold_analysis": fold_outcomes,
        "decision_gate_inputs": _decision_gate_inputs(rows),
    }


def _fold_threshold_value(
    variant_row: dict[str, Any],
    fold_index: int,
    key: str,
) -> Any:
    for fold in variant_row.get("per_fold", []):
        if int(fold["fold_index"]) == fold_index:
            return fold.get(key)
    return None


def _build_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Cross-Validation Comparison: {report['dataset']}", ""]

    rows = report["variants"]
    row_map = {row["name"]: row for row in rows}
    ordered_names = [row["name"] for row in rows]
    ari_ranking = report["rankings"]["ari_selected"]
    fold_analysis = report["fold_analysis"]
    gate = report["decision_gate_inputs"]

    lines.append("## Decision Gate Inputs")
    lines.append("")
    lines.append(f"- Best mean ARI: `{_fmt(gate['best_mean_ari'])}`")
    lines.append(
        "- Variants within 0.005 of best mean ARI: "
        + (
            ", ".join(f"`{name}`" for name in gate["variants_within_0_005_of_best_mean_ari"])
            if gate["variants_within_0_005_of_best_mean_ari"]
            else "none"
        )
    )
    lines.append("")

    lines.append("## ARI Ranking")
    lines.append("")
    lines.append(
        "| Rank | Variant | Mean ARI | Std ARI | Delta vs Best | Fold Wins | Outright Wins |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for ranked in ari_ranking:
        row = row_map[ranked["name"]]
        metrics = row["metrics"]["ari_selected"]
        delta_vs_best = gate["delta_vs_best_mean_ari"].get(ranked["name"])
        lines.append(
            f"| {ranked['rank']} | {ranked['name']} | {_fmt(metrics['mean'])} | {_fmt(metrics['std'])} | "
            f"{_fmt(delta_vs_best)} | "
            f"{_fmt(fold_analysis['fold_winner_counts'].get(ranked['name']))} | "
            f"{_fmt(fold_analysis['outright_winner_counts'].get(ranked['name']))} |"
        )
    lines.append("")

    lines.append("## Variant Summary")
    lines.append("")
    lines.append(
        "| Variant | Folds | Mean ARI | Std ARI | Mean Pairwise F1 | Mean BCubed F1 | Mean Val Singleton Rate | Mean Test Largest Cluster Share | Mean Seconds/Fold |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in ordered_names:
        row = row_map[name]
        metrics = row["metrics"]
        test_summary = row["test_cluster_profile_summary"]
        timing = row.get("timing", {}) or {}
        lines.append(
            f"| {name} | {_fmt(row.get('n_folds_with_data'))} | "
            f"{_fmt(metrics['ari_selected']['mean'])} | {_fmt(metrics['ari_selected']['std'])} | "
            f"{_fmt(metrics['pairwise_f1']['mean'])} | {_fmt(metrics['bcubed_f1']['mean'])} | "
            f"{_fmt(metrics['pred_singleton_rate']['mean'])} | "
            f"{_fmt((test_summary.get('largest_cluster_share_test') or {}).get('mean'))} | "
            f"{_fmt(timing.get('mean_per_fold_seconds'))} |"
        )
    lines.append("")

    lines.append("## Fold Winners")
    lines.append("")
    lines.append(
        "| Fold | Winner(s) | Best ARI | "
        + " | ".join(ordered_names)
        + " |"
    )
    lines.append(
        "| ---: | --- | ---: | "
        + " | ".join("---:" for _ in ordered_names)
        + " |"
    )
    for outcome in fold_analysis["outcomes"]:
        score_cells = [
            _fmt(outcome["scores"].get(name))
            for name in ordered_names
        ]
        lines.append(
            f"| {outcome['fold_index']} | {', '.join(outcome['winners'])} | "
            f"{_fmt(outcome['best_ari_selected'])} | "
            + " | ".join(score_cells)
            + " |"
        )
    lines.append("")

    lines.append("## Threshold Stability")
    lines.append("")
    lines.append(
        "| Variant | Val Threshold Mean | Val Threshold Std | Deploy Threshold Mean | Deploy Threshold Std | Unique Deploy Thresholds |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in ordered_names:
        summary = row_map[name]["threshold_summary"]
        val_thr = summary.get("validation_selected_threshold", {})
        deploy_thr = summary.get("deployment_threshold", {})
        lines.append(
            f"| {name} | {_fmt(val_thr.get('mean'))} | {_fmt(val_thr.get('std'))} | "
            f"{_fmt(deploy_thr.get('mean'))} | {_fmt(deploy_thr.get('std'))} | "
            f"{_fmt(deploy_thr.get('n_unique'))} |"
        )
    lines.append("")

    lines.append("## Thresholds By Fold")
    lines.append("")
    threshold_header = ["Fold"]
    for name in ordered_names:
        threshold_header.append(f"{name} val")
        threshold_header.append(f"{name} deploy")
    lines.append("| " + " | ".join(threshold_header) + " |")
    lines.append("| " + " | ".join(["---:"] + ["---:" for _ in threshold_header[1:]]) + " |")
    for fold_index in fold_analysis["fold_indices"]:
        cells = [str(fold_index)]
        for name in ordered_names:
            row = row_map[name]
            cells.append(_fmt(_fold_threshold_value(row, fold_index, "validation_selected_threshold")))
            cells.append(_fmt(_fold_threshold_value(row, fold_index, "deployment_threshold")))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Test Cluster Profile Summary")
    lines.append("")
    lines.append(
        "| Variant | Mean Test Clusters | Mean Test Singleton Rate | Mean Largest Cluster Share | Max Largest Cluster Share | Mean Max Cluster Size |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in ordered_names:
        test_summary = row_map[name]["test_cluster_profile_summary"]
        lines.append(
            f"| {name} | {_fmt((test_summary.get('n_clusters_test') or {}).get('mean'))} | "
            f"{_fmt((test_summary.get('singleton_rate_test') or {}).get('mean'))} | "
            f"{_fmt((test_summary.get('largest_cluster_share_test') or {}).get('mean'))} | "
            f"{_fmt((test_summary.get('largest_cluster_share_test') or {}).get('max'))} | "
            f"{_fmt((test_summary.get('max_cluster_size_test') or {}).get('mean'))} |"
        )
    lines.append("")

    lines.append("## Test Cluster Profile By Fold")
    lines.append("")
    for name in ordered_names:
        lines.append(f"### {name}")
        lines.append("")
        lines.append(
            "| Fold | Test Clusters | Test Singletons | Test Singleton Rate | Max Cluster Size | Largest Cluster Share |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for fold in row_map[name].get("per_fold", []):
            profile = fold.get("test_cluster_profile", {}) or {}
            lines.append(
                f"| {fold['fold_index']} | {_fmt(profile.get('n_clusters_test'))} | "
                f"{_fmt(profile.get('n_singletons_test'))} | {_fmt(profile.get('singleton_rate_test'))} | "
                f"{_fmt(profile.get('max_cluster_size_test'))} | {_fmt(profile.get('largest_cluster_share_test'))} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = []
    for spec in args.variant:
        name, summary_path, root_dir = _resolve_variant(spec)
        rows.append(_extract_variant(name, summary_path, root_dir, args.dataset))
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
