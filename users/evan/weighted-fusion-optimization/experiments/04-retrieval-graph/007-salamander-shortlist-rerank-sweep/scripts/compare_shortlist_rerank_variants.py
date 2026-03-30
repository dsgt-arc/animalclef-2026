#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from animalclef_pipeline.config import load_config
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata
from animalclef_pipeline.dataset_split import prepare_dataset_split
from animalclef_pipeline.eval import recall_at_k


KNOWN_VARIANT_ORDER = [
    "control-k050-b050-mutual-on-raw",
    "k050-b050-mutual-off-raw",
    "k050-b030-mutual-on-raw",
    "k075-b050-mutual-on-raw",
    "k100-b050-mutual-on-raw",
    "k100-b075-mutual-on-raw",
    "k050-b050-mutual-on-rr-k20-k6-l03",
    "k075-b050-mutual-on-rr-k20-k6-l03",
    "k075-b050-mutual-on-rr-k30-k6-l03",
]
VAL_METRICS = [
    "ari_selected",
    "pairwise_f1",
    "bcubed_f1",
    "pred_n_clusters",
    "pred_singleton_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Salamander shortlist/rerank discovery variants")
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
    return name, Path(raw_path).expanduser().resolve()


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


def _use_identity_grouped_cv(cfg) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    if strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}:
        return True
    if strategy in {"single_holdout", "holdout", "single"}:
        return False
    raise ValueError(
        f"Unsupported data.split_strategy='{cfg.data.split_strategy}'. "
        "Use 'identity_group_kfold' or 'single_holdout'."
    )


def _val_recall_metrics(run_dir: Path, dataset: str) -> dict[str, float | None]:
    final_path = run_dir / "_status" / "final.json"
    knn_path = run_dir / dataset / "val_knn_indices.npy"
    if not final_path.is_file() or not knn_path.is_file():
        return {"recall_at_10": None, "recall_at_20": None, "recall_at_50": None}

    final_payload = _load_json(final_path)
    config_path = final_payload.get("config_path")
    if not config_path:
        return {"recall_at_10": None, "recall_at_20": None, "recall_at_50": None}

    cfg = load_config(config_path)
    dataset_bundle, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = {bundle.name: bundle for bundle in list_dataset_bundles(meta, include=[dataset])}
    if dataset not in bundles:
        return {"recall_at_10": None, "recall_at_20": None, "recall_at_50": None}

    with tempfile.TemporaryDirectory(prefix="ac-shortlist-compare-") as tmpdir:
        split_state = prepare_dataset_split(
            cfg=cfg,
            bundle=bundles[dataset],
            out_root=Path(tmpdir),
            use_identity_cv=_use_identity_grouped_cv(cfg),
        )
        labels = split_state.val_df["identity"].astype(object).to_numpy()

    knn_indices = np.load(knn_path)
    return {
        "recall_at_10": recall_at_k(knn_indices, labels, 10),
        "recall_at_20": recall_at_k(knn_indices, labels, 20),
        "recall_at_50": recall_at_k(knn_indices, labels, 50),
    }


def _extract_run(name: str, run_dir: Path, dataset: str) -> dict[str, Any]:
    summary = _load_json(run_dir / "summary.json")
    ds = summary[dataset]
    retrieval = ds.get("retrieval", {}) or {}
    rerank = retrieval.get("rerank", {}) or {}
    validation_rerank = rerank.get("validation", {}) or {}
    rerank_config = validation_rerank.get("configured", {}) or {}
    rerank_stage = validation_rerank.get("stage", {}) or {}
    graph_diag_val = (ds.get("graph_diagnostics", {}) or {}).get("val", {}) or {}
    pair_counts = ds.get("pair_counts", {}) or {}
    return {
        "name": name,
        "retrieval": {
            "k": retrieval.get("k"),
            "b_local": retrieval.get("b_local"),
            "mutual_knn": retrieval.get("mutual_knn"),
            "rerank_config": rerank_config,
            "rerank_stage": rerank_stage,
        },
        "val": {
            key: (ds.get("val", {}) or {}).get(key)
            for key in VAL_METRICS + ["components_threshold"]
        },
        "val_recall": _val_recall_metrics(run_dir, dataset),
        "graph_diag_val": graph_diag_val,
        "pair_counts": pair_counts,
        "test_cluster_profile": _cluster_profile(run_dir / dataset / "clusters.csv"),
    }


def _ranking(variants: dict[str, dict[str, Any]], variant_order: list[str], metric: str) -> list[dict[str, Any]]:
    sortable = []
    for name in variant_order:
        value = variants[name]["val"].get(metric)
        if value is None:
            continue
        sortable.append((name, float(value)))
    sortable.sort(key=lambda item: item[1], reverse=True)
    return [
        {"rank": idx + 1, "variant": name, "value": value}
        for idx, (name, value) in enumerate(sortable)
    ]


def _rerank_label(row: dict[str, Any]) -> str:
    config = row["retrieval"]["rerank_config"]
    method = str(config.get("method") or "none")
    if method == "none":
        return "none"
    return f"{method}({config.get('k1')},{config.get('k2')},{config.get('lambda_value')})"


def _build_report(variants: dict[str, dict[str, Any]], variant_order: list[str], dataset: str) -> dict[str, Any]:
    reference_variant = "control-k050-b050-mutual-on-raw"
    if reference_variant not in variants:
        reference_variant = variant_order[0]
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

    lines = [f"# Shortlist/Rerank Variant Comparison: {report['dataset']}", ""]
    lines.append(f"Reference variant: `{report['reference_variant']}`")
    lines.append("")
    lines.append("## ARI Ranking")
    lines.append("")
    lines.append("| Rank | Variant | ari_selected |")
    lines.append("| --- | --- | ---: |")
    for row in report["rankings"]["ari_selected"]:
        lines.append(f"| {row['rank']} | {row['variant']} | {_fmt(row['value'])} |")

    lines.extend(["", "## Variant Summary", ""])
    lines.append(
        "| Variant | k | b_local | Mutual | Rerank | Applied | ARI | Pairwise F1 | BCubed F1 | "
        "R@10 | R@20 | R@50 | Val Local Pairs | Val Cross-ID Edge Rate | Val Bridge Risk Rate | "
        "Test Largest Cluster Share | Test Clusters |"
    )
    lines.append("| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in variant_order:
        row = variants[name]
        val = row["val"]
        recall = row["val_recall"]
        graph_diag_val = row["graph_diag_val"]
        pair_counts = row["pair_counts"]
        test = row["test_cluster_profile"]
        retrieval = row["retrieval"]
        lines.append(
            f"| {name} | {_fmt(retrieval['k'])} | {_fmt(retrieval['b_local'])} | {_fmt(retrieval['mutual_knn'])} | "
            f"{_rerank_label(row)} | {_fmt(retrieval['rerank_stage'].get('applied'))} | "
            f"{_fmt(val['ari_selected'])} | {_fmt(val['pairwise_f1'])} | {_fmt(val['bcubed_f1'])} | "
            f"{_fmt(recall['recall_at_10'])} | {_fmt(recall['recall_at_20'])} | {_fmt(recall['recall_at_50'])} | "
            f"{_fmt(pair_counts.get('val_local_pairs'))} | "
            f"{_fmt(graph_diag_val.get('cross_identity_edge_rate_after_prune'))} | "
            f"{_fmt(graph_diag_val.get('bridge_risk_rate_after_prune'))} | "
            f"{_fmt(test['largest_cluster_share_test'])} | {_fmt(test['n_clusters_test'])} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    names_and_dirs = [_resolve_variant(spec) for spec in args.variant]
    variant_order = _ordered_variant_names([name for name, _ in names_and_dirs])
    variants = {
        name: _extract_run(name, run_dir, args.dataset)
        for name, run_dir in names_and_dirs
    }
    report = _build_report(variants, variant_order, args.dataset)

    default_parent = Path(args.variant[0].split("=", 1)[1]).expanduser().resolve()
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else default_parent.parent / "comparison_shortlist_rerank_variants.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else default_parent.parent / "comparison_shortlist_rerank_variants.md"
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
