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

KNOWN_VARIANT_ORDER = [
    "canon-off",
    "canon-global-top",
    "canon-global-local-top",
    "canon-global-local-top-tta-off",
]

VARIANT_LABELS = {
    "canon-off": "Canon Off",
    "canon-global-top": "Canon Global Top",
    "canon-global-local-top": "Canon Global+Local Top",
    "canon-global-local-top-tta-off": "Canon Global+Local Top, TTA Off",
}

VARIANT_SETUP = {
    "canon-off": {
        "orientation_scope": "off",
        "tta": "vflip",
    },
    "canon-global-top": {
        "orientation_scope": "global-only",
        "tta": "vflip",
    },
    "canon-global-local-top": {
        "orientation_scope": "global+local",
        "tta": "vflip",
    },
    "canon-global-local-top-tta-off": {
        "orientation_scope": "global+local",
        "tta": "off",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Salamander orientation discovery variants")
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="Variant spec in the form name=/path/to/run_dir",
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
    return name, path


def _ordered_variant_names(names: list[str]) -> list[str]:
    known = [name for name in KNOWN_VARIANT_ORDER if name in names]
    unknown = sorted(name for name in names if name not in KNOWN_VARIANT_ORDER)
    return known + unknown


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


def _extract_run(name: str, run_dir: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(run_dir / "summary.json")
    ds = summary[dataset]
    diagnostics_path = run_dir / dataset / "diagnostics.json"
    diagnostics = _load_json(diagnostics_path) if diagnostics_path.is_file() else {}
    orientation_diag = (
        (diagnostics.get("preprocessing", {}) or {}).get("orientation_canonicalization", {}) or {}
    )
    return {
        "name": name,
        "label": VARIANT_LABELS.get(name, name),
        "run_dir": str(run_dir),
        "experiment_name": ds.get("experiment_name"),
        "fusion_method": ds.get("fusion_method_resolved", ds.get("fusion_method")),
        "backend": ds.get("backend"),
        "setup": {
            "orientation_scope": VARIANT_SETUP.get(name, {}).get("orientation_scope"),
            "tta": VARIANT_SETUP.get(name, {}).get("tta"),
            "orientation_enabled": orientation_diag.get("enabled"),
            "orientation_active_for_dataset": orientation_diag.get("active_for_dataset"),
            "apply_to_global": orientation_diag.get("apply_to_global"),
            "apply_to_local": orientation_diag.get("apply_to_local"),
            "canonical_target": orientation_diag.get("canonical_target"),
            "fallback_mode": orientation_diag.get("fallback_mode"),
            "preprocess_mode": (diagnostics.get("preprocessing", {}) or {}).get("mode"),
        },
        "val": {
            key: (ds.get("val", {}) or {}).get(key)
            for key in VAL_METRICS + ["components_threshold"]
        },
        "test_cluster_profile": _cluster_profile(run_dir / dataset / "clusters.csv"),
    }


def _delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return float(a) - float(b)
    except Exception:
        return None


def _ranking(variants: dict[str, dict[str, Any]], variant_order: list[str], metric: str) -> list[dict[str, Any]]:
    sortable = []
    for name in variant_order:
        value = variants[name]["val"].get(metric)
        if value is None:
            continue
        sortable.append((name, float(value)))
    sortable.sort(key=lambda item: item[1], reverse=True)
    return [
        {
            "rank": idx + 1,
            "variant": name,
            "label": variants[name]["label"],
            "value": value,
        }
        for idx, (name, value) in enumerate(sortable)
    ]


def _metric_row(variants: dict[str, dict[str, Any]], variant_order: list[str], key: str, metric: str) -> str:
    values = [variants[name][key].get(metric) for name in variant_order]
    return f"| {metric} | " + " | ".join(_fmt(value) for value in values) + " |"


def _delta_row(
    variants: dict[str, dict[str, Any]],
    variant_order: list[str],
    reference_variant: str,
    key: str,
    metric: str,
) -> str:
    control = variants[reference_variant][key].get(metric)
    deltas = [
        _delta(variants[name][key].get(metric), control)
        for name in variant_order
        if name != reference_variant
    ]
    return f"| {metric} | " + " | ".join(_fmt(value) for value in deltas) + " |"


def _build_report(variants: dict[str, dict[str, Any]], variant_order: list[str], dataset: str) -> dict[str, Any]:
    reference_variant = "canon-off" if "canon-off" in variants else variant_order[0]
    return {
        "dataset": dataset,
        "variant_order": variant_order,
        "reference_variant": reference_variant,
        "variants": variants,
        "rankings": {
            "ari_selected": _ranking(variants, variant_order, "ari_selected"),
            "pairwise_f1": _ranking(variants, variant_order, "pairwise_f1"),
            "bcubed_f1": _ranking(variants, variant_order, "bcubed_f1"),
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    variants = report["variants"]
    variant_order = report["variant_order"]
    reference_variant = report["reference_variant"]

    lines = [f"# Orientation Variant Comparison: {report['dataset']}", ""]
    lines.append(f"Reference variant: `{reference_variant}`")
    lines.append("")
    lines.append("## Variant Setup")
    lines.append("")
    lines.append(
        "| Variant | Orientation Scope | TTA | Orientation Active | Apply Global | Apply Local | Target |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |")
    for name in variant_order:
        setup = variants[name]["setup"]
        lines.append(
            f"| {variants[name]['label']} | {_fmt(setup.get('orientation_scope'))} | "
            f"{_fmt(setup.get('tta'))} | {_fmt(setup.get('orientation_active_for_dataset'))} | "
            f"{_fmt(setup.get('apply_to_global'))} | {_fmt(setup.get('apply_to_local'))} | "
            f"{_fmt(setup.get('canonical_target'))} |"
        )

    lines.extend(["", "## ARI Ranking", "", "| Rank | Variant | ari_selected |", "| --- | --- | ---: |"])
    for row in report["rankings"]["ari_selected"]:
        lines.append(f"| {row['rank']} | {row['label']} | {_fmt(row['value'])} |")

    lines.extend(["", "## Validation Metrics", ""])
    lines.append("| Metric | " + " | ".join(variants[name]["label"] for name in variant_order) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in variant_order) + " |")
    for metric in VAL_METRICS:
        lines.append(_metric_row(variants, variant_order, "val", metric))

    if len(variant_order) > 1:
        lines.extend(["", f"## Validation Deltas vs {variants[reference_variant]['label']}", ""])
        delta_variant_order = [name for name in variant_order if name != reference_variant]
        lines.append("| Metric | " + " | ".join(variants[name]["label"] for name in delta_variant_order) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in delta_variant_order) + " |")
        for metric in VAL_METRICS:
            lines.append(_delta_row(variants, variant_order, reference_variant, "val", metric))

    lines.extend(["", "## Test Cluster Profile", ""])
    lines.append("| Metric | " + " | ".join(variants[name]["label"] for name in variant_order) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in variant_order) + " |")
    for metric in TEST_METRICS:
        lines.append(_metric_row(variants, variant_order, "test_cluster_profile", metric))

    if len(variant_order) > 1:
        lines.extend(["", f"## Test Cluster Deltas vs {variants[reference_variant]['label']}", ""])
        delta_variant_order = [name for name in variant_order if name != reference_variant]
        lines.append("| Metric | " + " | ".join(variants[name]["label"] for name in delta_variant_order) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in delta_variant_order) + " |")
        for metric in TEST_METRICS:
            if metric == "n_test":
                continue
            lines.append(_delta_row(variants, variant_order, reference_variant, "test_cluster_profile", metric))

    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    resolved = [_resolve_variant(spec) for spec in args.variant]
    variant_order = _ordered_variant_names([name for name, _ in resolved])
    variants = {
        name: _extract_run(name, path, args.dataset)
        for name, path in resolved
    }
    report = _build_report(variants, variant_order, args.dataset)

    default_parent = resolved[0][1].parent
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else default_parent / "comparison_orientation_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else default_parent / "comparison_orientation_variants.md"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(_build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "reference_variant": report["reference_variant"],
                "output_json": str(output_json),
                "output_md": str(output_md),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
