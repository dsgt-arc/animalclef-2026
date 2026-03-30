#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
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


DATASET_TO_SPECIES_KEY = {
    "SalamanderID2025": "salamander",
    "LynxID2025": "lynx",
    "SeaTurtleID2022": "sea_turtle",
}


def _patch_transformers_remote_code_compat() -> None:
    from transformers import PreTrainedModel

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = property(lambda self: {})  # type: ignore[attr-defined]


def _patch_optional_shortlist_imports() -> None:
    if importlib.util.find_spec("open_clip") is not None:
        return
    if "open_clip" in sys.modules:
        return

    def _missing_open_clip(*_args, **_kwargs):
        raise RuntimeError(
            "open_clip is not installed in this runtime. "
            "This shortlist unexpectedly requested an OpenCLIP backbone; "
            "either keep the winning non-OpenCLIP shortlist settings or install open_clip_torch."
        )

    module = types.ModuleType("open_clip")
    module.create_model_and_transforms = _missing_open_clip
    module.create_model_from_pretrained = _missing_open_clip
    module.get_tokenizer = _missing_open_clip
    module.list_pretrained = lambda *_args, **_kwargs: []
    sys.modules["open_clip"] = module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an autoresearch shortlist branch against weighted-fusion baseline ARI."
    )
    parser.add_argument("--baseline-config", type=str, required=True)
    parser.add_argument("--baseline-summary", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--shortlist-root", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--species-key", type=str, default="")
    parser.add_argument("--experiment-name", type=str, required=True)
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


def _format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.6f}"


def _format_delta(lhs: float | None, rhs: float | None) -> str:
    if lhs is None or rhs is None:
        return "n/a"
    return f"{float(lhs) - float(rhs):+.6f}"


def _write_markdown_comparison(
    path: Path,
    *,
    dataset_name: str,
    species_key: str,
    baseline_name: str,
    baseline_ari: float,
    candidate_ari: float,
    baseline_pairwise_f1: float | None,
    candidate_pairwise_f1: float | None,
    baseline_bcubed_f1: float | None,
    candidate_bcubed_f1: float | None,
    baseline_threshold: float | None,
    candidate_threshold: float | None,
    budget_requested: int,
    budget_effective: int,
    val_pool_size: int,
    nested_fit_size: int,
    nested_eval_size: int,
) -> None:
    lines = [
        "# Autoresearch Shortlist vs 001 Baseline",
        "",
        f"- Dataset: `{dataset_name}`",
        f"- Species key: `{species_key}`",
        f"- Baseline experiment: `{baseline_name}`",
        f"- Candidate graph source: `active autoresearch {species_key} shortlist`",
        (
            f"- Candidate shortlist budget: requested `{budget_requested}`, "
            f"effective `{budget_effective}` on the `{val_pool_size}`-image validation pool"
        ),
        f"- Nested split: fit `{nested_fit_size}`, eval `{nested_eval_size}`",
        "",
        "## Validation Metrics",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| ari_selected | {baseline_ari:.6f} | {candidate_ari:.6f} | {candidate_ari - baseline_ari:+.6f} |",
        (
            f"| pairwise_f1 | {_format_metric(baseline_pairwise_f1)} "
            f"| {_format_metric(candidate_pairwise_f1)} "
            f"| {_format_delta(candidate_pairwise_f1, baseline_pairwise_f1)} |"
        ),
        (
            f"| bcubed_f1 | {_format_metric(baseline_bcubed_f1)} "
            f"| {_format_metric(candidate_bcubed_f1)} "
            f"| {_format_delta(candidate_bcubed_f1, baseline_bcubed_f1)} |"
        ),
        (
            f"| components_threshold | {_format_metric(baseline_threshold)} "
            f"| {_format_metric(candidate_threshold)} "
            f"| {_format_delta(candidate_threshold, baseline_threshold)} |"
        ),
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return {
            "type": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, np.ndarray):
        return {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _score_matrix_shapes(score_matrices: dict[str, object]) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for species_key, value in score_matrices.items():
        shape = getattr(value, "shape", None)
        if shape is None:
            try:
                shape = np.asarray(value).shape
            except Exception:
                continue
        shapes[str(species_key)] = [int(dim) for dim in tuple(shape)]
    return shapes


def _collect_shortlist_env() -> dict[str, str]:
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith("SHORTLIST_") and str(value).strip()
    }


def _materialize_predictions(
    *,
    predictions_by_query: dict[str, list[str]],
    score_matrices: dict[str, object],
    species_key: str,
    query_ids: list[str],
    gallery_ids: list[str],
    budget_effective: int,
) -> list[list[str]]:
    score_matrix_array: np.ndarray | None = None
    raw_score_matrix = score_matrices.get(species_key)
    if raw_score_matrix is not None:
        if isinstance(raw_score_matrix, torch.Tensor):
            score_matrix_array = raw_score_matrix.detach().cpu().numpy()
        else:
            score_matrix_array = np.asarray(raw_score_matrix)

    merged_predictions: list[list[str]] = []
    gallery_by_index = [str(gallery_id) for gallery_id in gallery_ids]
    gallery_set = set(gallery_by_index)
    for row_idx, query_id in enumerate(query_ids):
        query_id = str(query_id)
        candidate_ids: list[str] = []
        seen = {query_id}

        for gallery_id in predictions_by_query.get(query_id, []):
            gallery_id_text = str(gallery_id)
            if gallery_id_text not in gallery_set or gallery_id_text in seen:
                continue
            candidate_ids.append(gallery_id_text)
            seen.add(gallery_id_text)
            if len(candidate_ids) >= budget_effective:
                break

        if len(candidate_ids) < budget_effective and score_matrix_array is not None:
            row_scores = np.asarray(score_matrix_array[row_idx], dtype=np.float32)
            fallback_order = np.argsort(-row_scores, kind="stable")
            for gallery_idx in fallback_order.tolist():
                gallery_id_text = gallery_by_index[int(gallery_idx)]
                if gallery_id_text in seen:
                    continue
                candidate_ids.append(gallery_id_text)
                seen.add(gallery_id_text)
                if len(candidate_ids) >= budget_effective:
                    break

        if len(candidate_ids) < budget_effective:
            for gallery_id_text in gallery_by_index:
                if gallery_id_text in seen:
                    continue
                candidate_ids.append(gallery_id_text)
                seen.add(gallery_id_text)
                if len(candidate_ids) >= budget_effective:
                    break

        if len(candidate_ids) != budget_effective:
            raise RuntimeError(
                f"Query {query_id!r} produced {len(candidate_ids)} unique shortlist entries, "
                f"expected {budget_effective}."
            )
        merged_predictions.append(candidate_ids)
    return merged_predictions


def _candidate_summary(
    *,
    dataset_name: str,
    species_key: str,
    experiment_name: str,
    metrics: dict[str, object],
    cluster_model,
    split_info: dict[str, object],
    graph_stats_full: dict[str, object],
    graph_stats_eval: dict[str, object],
    budget_requested: int,
    budget_effective: int,
    shortlist_root: Path,
    prepare_module,
    strategy_module,
    shortlist_env: dict[str, str],
    shortlist_artifacts: dict[str, object],
    score_matrix_shapes: dict[str, list[int]],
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
                "source": "autoresearch_active_strategy",
                "species_key": species_key,
                "shortlist_root": str(shortlist_root),
                "prepare_path": str(Path(prepare_module.__file__).resolve()),
                "strategy_path": str(Path(strategy_module.__file__).resolve()),
                "rank_affinity_source": "shortlist_predictions",
                "score_matrices_present": bool(score_matrix_shapes),
                "score_matrix_shapes": score_matrix_shapes,
                "env_overrides": shortlist_env,
                "artifacts": shortlist_artifacts,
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

    species_key = str(args.species_key).strip() or DATASET_TO_SPECIES_KEY.get(dataset_name, "")
    if not species_key:
        raise KeyError(
            f"Dataset '{dataset_name}' is not mapped to a shortlist species. "
            "Pass --species-key explicitly."
        )

    shortlist_env = _collect_shortlist_env()
    _patch_transformers_remote_code_compat()
    _patch_optional_shortlist_imports()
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

    resolved_paths = _resolve_image_paths(val_df, Path(dataset.root))
    shortlist_frame = pd.DataFrame(
        {
            "image_id": val_df["image_id"].astype(str).tolist(),
            "image_path": resolved_paths.tolist(),
            "species": [species_key] * len(val_df),
            "individual_id": val_df["identity"].astype(str).tolist(),
        }
    )
    split = SpeciesEvalSplit(
        species=species_key,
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
                "species_key": species_key,
                "n_val": int(len(val_df)),
                "budget_requested": budget_requested,
                "budget_effective": budget_effective,
                "device": str(device),
                "shortlist_root": str(shortlist_root),
                "strategy_path": str(Path(strategy_module.__file__).resolve()),
                "shortlist_env": shortlist_env,
            },
            indent=2,
        ),
        flush=True,
    )

    with torch.inference_mode():
        shortlist_outputs = strategy_module.generate_shortlists(
            {species_key: split},
            budget_effective,
            device,
            output_dir / "strategy_artifacts",
        )

    predictions_by_query = {
        str(query_id): [str(gallery_id) for gallery_id in shortlist]
        for query_id, shortlist in (shortlist_outputs.get("predictions", {}) or {}).items()
    }
    score_matrices = shortlist_outputs.get("score_matrices", {}) or {}
    shortlist_artifacts = _json_safe(shortlist_outputs.get("artifacts", {}) or {})
    merged_predictions = _materialize_predictions(
        predictions_by_query=predictions_by_query,
        score_matrices=score_matrices,
        species_key=species_key,
        query_ids=shortlist_frame["image_id"].astype(str).tolist(),
        gallery_ids=shortlist_frame["image_id"].astype(str).tolist(),
        budget_effective=budget_effective,
    )

    directed_affinity, sim01 = _build_rank_affinity(
        merged_predictions,
        shortlist_frame["image_id"].astype(str).tolist(),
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
    for query_id, shortlist in zip(shortlist_frame["image_id"].astype(str).tolist(), merged_predictions, strict=True):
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
    if baseline_val.get("ari_selected") is None:
        raise RuntimeError(f"Baseline summary has no ari_selected for dataset '{dataset_name}'.")
    baseline_ari = float(baseline_val["ari_selected"])
    candidate_ari = float(metrics["ari_selected"])
    comparison_payload = {
        "dataset": dataset_name,
        "species_key": species_key,
        "baseline_experiment_name": baseline_dataset.get("experiment_name"),
        "baseline_summary_path": str(baseline_summary_path),
        "candidate_summary_path": str(output_dir / "summary.json"),
        "budget_requested": budget_requested,
        "budget_effective": budget_effective,
        "validation_pool_size": int(len(val_df)),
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
    score_matrix_shapes = _score_matrix_shapes(score_matrices)
    candidate_summary = _candidate_summary(
        dataset_name=dataset_name,
        species_key=species_key,
        experiment_name=str(args.experiment_name),
        metrics=metrics,
        cluster_model=cluster_model,
        split_info=split_info,
        graph_stats_full=graph_stats_full,
        graph_stats_eval=graph_stats_eval,
        budget_requested=budget_requested,
        budget_effective=budget_effective,
        shortlist_root=shortlist_root,
        prepare_module=prepare_module,
        strategy_module=strategy_module,
        shortlist_env=shortlist_env,
        shortlist_artifacts=shortlist_artifacts if isinstance(shortlist_artifacts, dict) else {},
        score_matrix_shapes=score_matrix_shapes,
        runtime_seconds=runtime_seconds,
        device=device,
    )

    summary_path = output_dir / "summary.json"
    _write_json(summary_path, candidate_summary)
    _write_json(output_dir / "candidate_metrics.json", metrics)
    _write_json(output_dir / "shortlist_artifacts.json", shortlist_artifacts)
    _write_json(output_dir / "shortlist_env.json", shortlist_env)
    _write_json(output_dir / "comparison_vs_001-baseline-megadescriptor.json", comparison_payload)
    _write_json(
        output_dir / "run_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_name": str(args.experiment_name),
            "dataset": dataset_name,
            "species_key": species_key,
            "baseline_config": str(baseline_config_path),
            "baseline_summary": str(baseline_summary_path),
            "shortlist_root": str(shortlist_root),
            "prepare_path": str(Path(prepare_module.__file__).resolve()),
            "strategy_path": str(Path(strategy_module.__file__).resolve()),
            "device": str(device),
            "budget_requested": budget_requested,
            "budget_effective": budget_effective,
            "shortlist_env": shortlist_env,
            "score_matrix_shapes": score_matrix_shapes,
        },
    )

    _write_markdown_comparison(
        output_dir / "comparison_vs_001-baseline-megadescriptor.md",
        dataset_name=dataset_name,
        species_key=species_key,
        baseline_name=str(baseline_dataset.get("experiment_name")),
        baseline_ari=baseline_ari,
        candidate_ari=candidate_ari,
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
        val_pool_size=int(len(val_df)),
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
                "species_key": species_key,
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
