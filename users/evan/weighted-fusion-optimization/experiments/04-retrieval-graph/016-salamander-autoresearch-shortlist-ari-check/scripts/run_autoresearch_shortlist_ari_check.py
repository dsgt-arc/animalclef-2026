#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[4]
SRC_DIR = REPO_ROOT / "src"
for candidate in (REPO_ROOT, SRC_DIR):
    candidate_text = str(candidate)
    if candidate_text not in sys.path:
        sys.path.insert(0, candidate_text)

from animalclef_pipeline.config import load_config  # noqa: E402
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata  # noqa: E402
from animalclef_pipeline.dataset_fit import _resolve_nested_validation_split  # noqa: E402
from animalclef_pipeline.dataset_split import prepare_dataset_split  # noqa: E402
from animalclef_pipeline.run_experiment import _use_identity_grouped_cv  # noqa: E402
from animalclef_pipeline.stages.cluster_stage import (  # noqa: E402
    fit_clustering_model,
    predict_clusters,
)
from animalclef_pipeline.stages.evaluate_stage import compute_validation_metrics  # noqa: E402
from animalclef_pipeline.stages.fuse_stage import FittedFusionModel  # noqa: E402
from animalclef_pipeline.utils import set_seed  # noqa: E402


def _patch_transformers_remote_code_compat() -> None:
    from transformers import PreTrainedModel

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = property(lambda self: {})  # type: ignore[attr-defined]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the active autoresearch Salamander shortlist against weighted-fusion baseline ARI."
    )
    parser.add_argument("--baseline-config", type=str, required=True)
    parser.add_argument("--baseline-summary", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--shortlist-root", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="SalamanderID2025")
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _resolve_device(value: str) -> torch.device:
    requested = str(value).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no visible GPU is available.")
    return device


def _load_shortlist_modules(shortlist_root: Path):
    shortlist_root_text = str(shortlist_root)
    if shortlist_root_text not in sys.path:
        sys.path.insert(0, shortlist_root_text)
    prepare = importlib.import_module("shortlist.prepare")
    strategy = importlib.import_module("shortlist.strategy")
    return prepare, strategy


def _resolve_image_paths(val_df: pd.DataFrame, dataset_root: Path) -> pd.Series:
    def resolve_one(value: object) -> str:
        path = Path(str(value))
        if not path.is_absolute():
            path = dataset_root / path
        return str(path.resolve())

    resolved = val_df["path"].map(resolve_one)
    missing = [path for path in resolved.tolist() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Validation split references missing images. Example: {missing[0]}")
    return resolved


def _build_rank_affinity(
    merged_predictions: list[list[str]],
    image_ids: list[str],
    *,
    budget_effective: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(image_ids)
    index_by_id = {image_id: idx for idx, image_id in enumerate(image_ids)}
    directed = np.zeros((n, n), dtype=np.float32)
    if budget_effective <= 0:
        return directed, directed.copy()
    for row_idx, shortlist in enumerate(merged_predictions):
        for rank, gallery_id in enumerate(shortlist, start=1):
            col_idx = index_by_id[gallery_id]
            directed[row_idx, col_idx] = float(budget_effective - rank + 1) / float(budget_effective)
    symmetric = 0.5 * (directed + directed.T)
    np.fill_diagonal(symmetric, 1.0)
    return directed, symmetric


def _graph_stats(sim01: np.ndarray, *, threshold: float, identities: np.ndarray) -> dict[str, float | int | None]:
    n = int(sim01.shape[0])
    if n == 0:
        return {
            "n_nodes": 0,
            "n_edges": 0,
            "mean_degree": 0.0,
            "max_degree": 0.0,
            "cross_identity_edge_rate": None,
        }
    rows, cols = np.triu_indices(n, k=1)
    keep = np.isfinite(sim01[rows, cols]) & (sim01[rows, cols] >= float(threshold))
    rows = rows[keep]
    cols = cols[keep]
    n_edges = int(rows.size)
    degrees = np.bincount(
        np.concatenate([rows, cols]).astype(np.int32, copy=False),
        minlength=n,
    )
    cross_identity_rate: float | None = None
    if n_edges > 0:
        cross_identity_rate = float(np.mean(identities[rows] != identities[cols]))
    return {
        "n_nodes": n,
        "n_edges": n_edges,
        "mean_degree": float(degrees.mean()),
        "max_degree": float(degrees.max()) if degrees.size else 0.0,
        "cross_identity_edge_rate": cross_identity_rate,
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_markdown_comparison(
    path: Path,
    *,
    dataset_name: str,
    baseline_name: str,
    baseline_ari: float,
    candidate_ari: float,
    ari_delta: float,
    baseline_pairwise_f1: float | None,
    candidate_pairwise_f1: float | None,
    baseline_bcubed_f1: float | None,
    candidate_bcubed_f1: float | None,
    baseline_threshold: float | None,
    candidate_threshold: float | None,
    budget_requested: int,
    budget_effective: int,
    nested_fit_size: int,
    nested_eval_size: int,
) -> None:
    lines = [
        "# Salamander Autoresearch Shortlist vs 001 Baseline",
        "",
        f"- Dataset: `{dataset_name}`",
        f"- Baseline experiment: `{baseline_name}`",
        f"- Candidate graph source: `active autoresearch Salamander shortlist`",
        f"- Candidate shortlist budget: requested `{budget_requested}`, effective `{budget_effective}` on the `207`-image validation pool",
        f"- Nested split: fit `{nested_fit_size}`, eval `{nested_eval_size}`",
        "",
        "## Validation Metrics",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| ari_selected | {baseline_ari:.6f} | {candidate_ari:.6f} | {ari_delta:+.6f} |",
        f"| pairwise_f1 | {baseline_pairwise_f1 if baseline_pairwise_f1 is not None else 'n/a'} | {candidate_pairwise_f1 if candidate_pairwise_f1 is not None else 'n/a'} | {((candidate_pairwise_f1 - baseline_pairwise_f1) if (baseline_pairwise_f1 is not None and candidate_pairwise_f1 is not None) else 'n/a')} |",
        f"| bcubed_f1 | {baseline_bcubed_f1 if baseline_bcubed_f1 is not None else 'n/a'} | {candidate_bcubed_f1 if candidate_bcubed_f1 is not None else 'n/a'} | {((candidate_bcubed_f1 - baseline_bcubed_f1) if (baseline_bcubed_f1 is not None and candidate_bcubed_f1 is not None) else 'n/a')} |",
        f"| components_threshold | {baseline_threshold if baseline_threshold is not None else 'n/a'} | {candidate_threshold if candidate_threshold is not None else 'n/a'} | {((candidate_threshold - baseline_threshold) if (baseline_threshold is not None and candidate_threshold is not None) else 'n/a')} |",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rescue_size_stats(rescue_sizes: torch.Tensor) -> dict[str, object]:
    values = rescue_sizes.detach().to(dtype=torch.long, device="cpu").tolist()
    counts = {str(value): values.count(value) for value in sorted(set(values))}
    return {
        "min": int(min(values)) if values else 0,
        "max": int(max(values)) if values else 0,
        "mean": float(sum(values) / len(values)) if values else 0.0,
        "counts": counts,
    }


def _candidate_summary(
    *,
    dataset_name: str,
    experiment_name: str,
    metrics: dict[str, object],
    cluster_model,
    split_info: dict[str, object],
    graph_stats_full: dict[str, object],
    graph_stats_eval: dict[str, object],
    budget_requested: int,
    budget_effective: int,
    rescue_size_stats: dict[str, object],
    strategy_module,
    runtime_seconds: float,
    device: torch.device,
) -> dict[str, object]:
    return {
        dataset_name: {
            "experiment_name": experiment_name,
            "dataset": dataset_name,
            "backend": cluster_model.backend,
            "cluster_params": dict(cluster_model.params),
            "fusion_method": "shortlist_rank_affinity",
            "fusion_method_resolved": "shortlist_rank_affinity",
            "local": {
                "skip_matching": True,
            },
            "retrieval": {
                "shortlist_budget_requested": int(budget_requested),
                "shortlist_budget_effective": int(budget_effective),
                "graph_weighting": "symmetric_mean_linear_rank_affinity",
                "self_matches_removed": True,
            },
            "shortlist": {
                "source": "autoresearch_salamander_active_strategy",
                "strategy_path": str(Path(strategy_module.__file__).resolve()),
                "primary_model": str(strategy_module.PRIMARY_MODEL_NAME),
                "rescue_model": str(strategy_module.SALAMANDER_RESCUE_MODEL_NAME),
                "rescue_tail_low": int(min(strategy_module.SALAMANDER_MEGA_RESCUE_MIN, budget_effective)),
                "rescue_tail_high": int(min(strategy_module.SALAMANDER_MEGA_RESCUE_MAX, budget_effective)),
                "rescue_size_stats": rescue_size_stats,
                "selector_top_k": int(min(strategy_module.SALAMANDER_RESCUE_OVERLAP_TOP_K, budget_effective)),
                "selector_threshold": int(strategy_module.SALAMANDER_RESCUE_OVERLAP_THRESHOLD),
                "supported_promotion_cap": int(strategy_module.SALAMANDER_RESCUE_SUPPORTED_PROMOTION_CAP),
                "supported_pool_top_k": int(strategy_module.SALAMANDER_RESCUE_SUPPORTED_POOL_TOP_K),
            },
            "split": split_info,
            "runtime": {
                "device": str(device),
                "wall_seconds": float(runtime_seconds),
            },
            "graph_diagnostics": {
                "val_full_thresholded": graph_stats_full,
                "val_eval_thresholded": graph_stats_eval,
            },
            "val": metrics,
        }
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = str(args.dataset)
    baseline_config_path = Path(args.baseline_config).expanduser().resolve()
    baseline_summary_path = Path(args.baseline_summary).expanduser().resolve()
    shortlist_root = Path(args.shortlist_root).expanduser().resolve()
    if not shortlist_root.exists():
        raise FileNotFoundError(f"Shortlist root not found: {shortlist_root}")

    _patch_transformers_remote_code_compat()
    prepare_module, strategy_module = _load_shortlist_modules(shortlist_root)
    SpeciesEvalSplit = prepare_module.SpeciesEvalSplit

    cfg = load_config(baseline_config_path)
    set_seed(cfg.experiment.seed)
    device = _resolve_device(args.device)

    dataset, meta, _sample = load_competition_metadata(cfg.data.root_dir)
    bundles = {
        bundle.name: bundle
        for bundle in list_dataset_bundles(meta, include=cfg.data.datasets)
    }
    if dataset_name not in bundles:
        raise KeyError(f"Dataset '{dataset_name}' not found in baseline bundle selection.")
    split_state = prepare_dataset_split(
        cfg=cfg,
        bundle=bundles[dataset_name],
        out_root=output_dir / "_split_cache",
        use_identity_cv=_use_identity_grouped_cv(cfg),
    )

    val_df = split_state.val_df.reset_index(drop=True).copy()
    if len(val_df) < 2:
        raise RuntimeError(f"Need at least 2 validation rows, got {len(val_df)}")
    if dataset_name != "SalamanderID2025":
        raise ValueError("This audit currently only supports SalamanderID2025.")

    resolved_paths = _resolve_image_paths(val_df, Path(dataset.root))
    shortlist_frame = pd.DataFrame(
        {
            "image_id": val_df["image_id"].astype(str).tolist(),
            "image_path": resolved_paths.tolist(),
            "species": ["salamander"] * len(val_df),
            "individual_id": val_df["identity"].astype(str).tolist(),
        }
    )
    split = SpeciesEvalSplit(
        species="salamander",
        queries=shortlist_frame.copy(),
        gallery=shortlist_frame.copy(),
    )

    budget_requested = int(args.budget)
    budget_effective = min(budget_requested, max(1, len(shortlist_frame) - 1))
    if budget_effective <= 0:
        raise RuntimeError("Effective shortlist budget resolved to zero.")

    print(
        json.dumps(
            {
                "event": "start",
                "dataset": dataset_name,
                "n_val": int(len(val_df)),
                "budget_requested": budget_requested,
                "budget_effective": budget_effective,
                "device": str(device),
                "strategy_path": str(Path(strategy_module.__file__).resolve()),
            },
            indent=2,
        ),
        flush=True,
    )

    with torch.inference_mode():
        primary_scores, primary_metadata = strategy_module._compute_species_scores_and_metadata(
            split,
            device,
            species="salamander",
            model_name=strategy_module.PRIMARY_MODEL_NAME,
        )
        rescue_scores = strategy_module._compute_species_scores(
            split,
            device,
            species="salamander",
            model_name=strategy_module.SALAMANDER_RESCUE_MODEL_NAME,
        )

    if primary_scores.shape != rescue_scores.shape:
        raise RuntimeError(
            f"Primary/rescue score shape mismatch: {tuple(primary_scores.shape)} vs {tuple(rescue_scores.shape)}"
        )
    if primary_scores.ndim != 2 or primary_scores.shape[0] != primary_scores.shape[1]:
        raise RuntimeError(f"Expected square score matrices, got {tuple(primary_scores.shape)}")

    diag = torch.arange(primary_scores.shape[0], dtype=torch.long)
    primary_scores = primary_scores.clone()
    rescue_scores = rescue_scores.clone()
    primary_scores[diag, diag] = float("-inf")
    rescue_scores[diag, diag] = float("-inf")

    selected_identity_sets = None
    if primary_metadata is not None:
        selected_identity_sets = primary_metadata.get("selected_identity_sets")
    supported_rescue_indices = None
    if (
        selected_identity_sets is not None
        and strategy_module.SALAMANDER_RESCUE_SUPPORTED_PROMOTION_CAP > 0
        and strategy_module.SALAMANDER_RESCUE_SUPPORTED_POOL_TOP_K > budget_effective
    ):
        supported_rescue_indices = torch.topk(
            rescue_scores,
            k=min(strategy_module.SALAMANDER_RESCUE_SUPPORTED_POOL_TOP_K, rescue_scores.shape[1]),
            dim=1,
        ).indices.tolist()

    rescue_sizes = strategy_module._compute_query_rescue_sizes(
        primary_scores,
        rescue_scores,
        budget=budget_effective,
    )
    merge_stats: dict[str, object] = {}
    merged_predictions = strategy_module._merge_tail_rescue_rankings(
        primary_scores,
        rescue_scores,
        shortlist_frame["image_id"].tolist(),
        shortlist_frame["individual_id"].tolist(),
        shortlist_frame["image_path"].tolist(),
        shortlist_frame["image_path"].tolist(),
        budget=budget_effective,
        rescue_sizes=rescue_sizes,
        selected_identity_sets=selected_identity_sets,
        supported_rescue_indices=supported_rescue_indices,
        device=device,
        merge_stats=merge_stats,
    )

    directed_affinity, sim01 = _build_rank_affinity(
        merged_predictions,
        shortlist_frame["image_id"].tolist(),
        budget_effective=budget_effective,
    )

    fit_idx, eval_idx, nested_info = _resolve_nested_validation_split(cfg=cfg, val_df=val_df)
    fit_labels = pd.factorize(val_df.iloc[fit_idx]["identity"].astype(str), sort=True)[0].astype(np.int32, copy=False)
    eval_labels = pd.factorize(val_df.iloc[eval_idx]["identity"].astype(str), sort=True)[0].astype(np.int32, copy=False)

    fit_sim = sim01[np.ix_(fit_idx, fit_idx)]
    eval_sim = sim01[np.ix_(eval_idx, eval_idx)]
    cluster_model = fit_clustering_model(
        sim01=fit_sim,
        labels_int=fit_labels,
        clustering_cfg=cfg.clustering,
        connectivity=None,
    )
    eval_pred = predict_clusters(
        cluster_model,
        sim01=eval_sim,
        connectivity=None,
    )
    fusion_model = FittedFusionModel(method="shortlist_rank_affinity", alpha=1.0)
    metrics = compute_validation_metrics(
        y_true_int=eval_labels,
        y_pred=eval_pred,
        clustering_model=cluster_model,
        fusion_model=fusion_model,
        nested_info=nested_info,
    )

    full_pred = predict_clusters(
        cluster_model,
        sim01=sim01,
        connectivity=None,
    )
    threshold = float(cluster_model.params.get("threshold", math.nan))
    identity_values = val_df["identity"].astype(str).to_numpy()
    graph_stats_full = _graph_stats(sim01, threshold=threshold, identities=identity_values)
    graph_stats_eval = _graph_stats(
        eval_sim,
        threshold=threshold,
        identities=val_df.iloc[eval_idx]["identity"].astype(str).to_numpy(),
    )

    shortlist_rows: list[dict[str, object]] = []
    for query_id, shortlist in zip(shortlist_frame["image_id"].tolist(), merged_predictions, strict=True):
        for rank, gallery_id in enumerate(shortlist, start=1):
            shortlist_rows.append(
                {
                    "query_id": query_id,
                    "rank": rank,
                    "gallery_id": gallery_id,
                }
            )
    shortlist_rankings = pd.DataFrame(shortlist_rows)

    full_clusters = pd.DataFrame(
        {
            "image_id": val_df["image_id"].astype(str),
            "identity": val_df["identity"].astype(str),
            "cluster": [f"cluster_{dataset_name}_{int(label)}" for label in full_pred.tolist()],
        }
    )
    eval_clusters = pd.DataFrame(
        {
            "image_id": val_df.iloc[eval_idx]["image_id"].astype(str).tolist(),
            "identity": val_df.iloc[eval_idx]["identity"].astype(str).tolist(),
            "cluster": [f"cluster_{dataset_name}_{int(label)}" for label in eval_pred.tolist()],
        }
    )

    baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
    if dataset_name not in baseline_summary:
        raise KeyError(f"Dataset '{dataset_name}' not found in baseline summary: {baseline_summary_path}")
    baseline_dataset = baseline_summary[dataset_name]
    baseline_val = baseline_dataset.get("val", {}) or {}
    baseline_ari = float(baseline_val.get("ari_selected"))
    candidate_ari = float(metrics["ari_selected"])
    comparison_payload = {
        "dataset": dataset_name,
        "baseline_experiment_name": baseline_dataset.get("experiment_name"),
        "baseline_summary_path": str(baseline_summary_path),
        "candidate_summary_path": str(output_dir / "summary.json"),
        "budget_requested": budget_requested,
        "budget_effective": budget_effective,
        "nested_fit_size": int(nested_info.get("fit_size", 0)),
        "nested_eval_size": int(nested_info.get("eval_size", 0)),
        "baseline": {
            "ari_selected": baseline_ari,
            "pairwise_f1": baseline_val.get("pairwise_f1"),
            "bcubed_f1": baseline_val.get("bcubed_f1"),
            "components_threshold": baseline_val.get("components_threshold"),
        },
        "candidate": {
            "ari_selected": candidate_ari,
            "pairwise_f1": metrics.get("pairwise_f1"),
            "bcubed_f1": metrics.get("bcubed_f1"),
            "components_threshold": metrics.get("components_threshold"),
        },
        "delta_candidate_minus_baseline": {
            "ari_selected": candidate_ari - baseline_ari,
            "pairwise_f1": (
                None
                if baseline_val.get("pairwise_f1") is None or metrics.get("pairwise_f1") is None
                else float(metrics["pairwise_f1"]) - float(baseline_val["pairwise_f1"])
            ),
            "bcubed_f1": (
                None
                if baseline_val.get("bcubed_f1") is None or metrics.get("bcubed_f1") is None
                else float(metrics["bcubed_f1"]) - float(baseline_val["bcubed_f1"])
            ),
            "components_threshold": (
                None
                if baseline_val.get("components_threshold") is None or metrics.get("components_threshold") is None
                else float(metrics["components_threshold"]) - float(baseline_val["components_threshold"])
            ),
        },
    }

    split_info = dict(split_state.split_info)
    split_info["nested_tuning_info"] = nested_info

    runtime_seconds = time.perf_counter() - started
    candidate_summary = _candidate_summary(
        dataset_name=dataset_name,
        experiment_name="016-salamander-autoresearch-shortlist-ari-check",
        metrics=metrics,
        cluster_model=cluster_model,
        split_info=split_info,
        graph_stats_full=graph_stats_full,
        graph_stats_eval=graph_stats_eval,
        budget_requested=budget_requested,
        budget_effective=budget_effective,
        rescue_size_stats=_rescue_size_stats(rescue_sizes),
        strategy_module=strategy_module,
        runtime_seconds=runtime_seconds,
        device=device,
    )

    summary_path = output_dir / "summary.json"
    _write_json(summary_path, candidate_summary)
    _write_json(output_dir / "candidate_metrics.json", metrics)
    _write_json(output_dir / "merge_stats.json", merge_stats)
    _write_json(output_dir / "comparison_vs_001-baseline-megadescriptor.json", comparison_payload)
    _write_json(
        output_dir / "run_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "baseline_config": str(baseline_config_path),
            "baseline_summary": str(baseline_summary_path),
            "shortlist_root": str(shortlist_root),
            "strategy_path": str(Path(strategy_module.__file__).resolve()),
            "device": str(device),
            "budget_requested": budget_requested,
            "budget_effective": budget_effective,
        },
    )

    _write_markdown_comparison(
        output_dir / "comparison_vs_001-baseline-megadescriptor.md",
        dataset_name=dataset_name,
        baseline_name=str(baseline_dataset.get("experiment_name")),
        baseline_ari=baseline_ari,
        candidate_ari=candidate_ari,
        ari_delta=candidate_ari - baseline_ari,
        baseline_pairwise_f1=(
            None if baseline_val.get("pairwise_f1") is None else float(baseline_val["pairwise_f1"])
        ),
        candidate_pairwise_f1=(None if metrics.get("pairwise_f1") is None else float(metrics["pairwise_f1"])),
        baseline_bcubed_f1=(
            None if baseline_val.get("bcubed_f1") is None else float(baseline_val["bcubed_f1"])
        ),
        candidate_bcubed_f1=(None if metrics.get("bcubed_f1") is None else float(metrics["bcubed_f1"])),
        baseline_threshold=(
            None
            if baseline_val.get("components_threshold") is None
            else float(baseline_val["components_threshold"])
        ),
        candidate_threshold=(
            None
            if metrics.get("components_threshold") is None
            else float(metrics["components_threshold"])
        ),
        budget_requested=budget_requested,
        budget_effective=budget_effective,
        nested_fit_size=int(nested_info.get("fit_size", 0)),
        nested_eval_size=int(nested_info.get("eval_size", 0)),
    )

    shortlist_rankings.to_csv(output_dir / "shortlist_rankings.csv", index=False)
    full_clusters.to_csv(output_dir / "val_clusters_full.csv", index=False)
    eval_clusters.to_csv(output_dir / "val_clusters_eval.csv", index=False)
    np.save(output_dir / "directed_rank_affinity.npy", directed_affinity)
    np.save(output_dir / "symmetric_rank_affinity.npy", sim01)

    print(
        json.dumps(
            {
                "event": "complete",
                "dataset": dataset_name,
                "candidate_ari_selected": candidate_ari,
                "baseline_ari_selected": baseline_ari,
                "ari_delta": candidate_ari - baseline_ari,
                "components_threshold": metrics.get("components_threshold"),
                "summary_path": str(summary_path),
                "comparison_path": str(output_dir / "comparison_vs_001-baseline-megadescriptor.json"),
                "runtime_seconds": runtime_seconds,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
