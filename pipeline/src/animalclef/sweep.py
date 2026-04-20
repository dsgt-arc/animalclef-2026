"""Cached dev-benchmark threshold sweep helpers.

This module evaluates clustering / attachment parameter candidates against a
*fixed* principled dev root and *cached* ``scored_pairs.parquet`` artifacts.
That keeps the inner loop honest and cheap:

- no changes to the dev split during tuning,
- no rerunning feature extraction / local matching for each threshold tweak,
- the exact production clustering + submission logic is reused.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

from .data import get_species_meta, load_dataset
from .tasks.base import ALL_SPECIES, SPECIES_WITH_TRAIN
from .tasks.clustering import attach_components_to_known, cluster_test_pairs
from .tasks.submission import compute_ari, make_submission_labels

TUNABLE_KEYS: tuple[str, ...] = (
    "tau_core",
    "tau_expand",
    "leiden_resolution",
    "leiden_edge_floor",
    "known_attach_p",
    "known_attach_margin",
    "known_attach_support",
    "min_common_nbrs",
)


@dataclass(frozen=True)
class CachedSpeciesInputs:
    species: str
    pair_tt: pd.DataFrame
    pair_tg: pd.DataFrame
    test_meta: pd.DataFrame
    train_meta: pd.DataFrame
    truth: pd.DataFrame


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_base_species_configs(config_path: Path | str) -> dict[str, dict[str, Any]]:
    """Load merged per-species configs from ``species_config.yaml``."""
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}
    defaults = raw.get("defaults", {}) or {}
    species_raw = raw.get("species", {}) or {}
    return {
        species: {**defaults, **(species_raw.get(species, {}) or {})}
        for species in ALL_SPECIES
    }


def load_candidates(candidates_jsonl: Path | str) -> list[dict[str, Any]]:
    """Load one JSON candidate per non-empty, non-comment line."""
    path = Path(candidates_jsonl)
    out: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.append(json.loads(line))
    if not out:
        raise ValueError(f"No candidates found in {path}")
    return out


def parse_leiden_seeds(leiden_seeds: str | Sequence[int] | None) -> list[int]:
    """Parse a comma-separated Leiden seed list."""
    if leiden_seeds is None:
        return []
    if isinstance(leiden_seeds, str):
        raw_parts = [part.strip() for part in leiden_seeds.split(",")]
        return [int(part) for part in raw_parts if part]
    return [int(seed) for seed in leiden_seeds]


def build_effective_species_config(
    base_cfgs: dict[str, dict[str, Any]],
    candidate: dict[str, Any],
    species: str,
) -> dict[str, Any]:
    """Apply candidate defaults + per-species overrides to one species config."""
    cfg = dict(base_cfgs[species])
    cfg.update(candidate.get("defaults", {}) or {})
    cfg.update((candidate.get("species", {}) or {}).get(species, {}) or {})
    return cfg


def load_cached_inputs(
    data_root: Path | str,
    artifact_root: Path | str,
    species_names: Sequence[str] = ALL_SPECIES,
) -> dict[str, CachedSpeciesInputs]:
    """Load dev metadata + cached scored-pair artifacts once per sweep job."""
    data_root = Path(data_root).expanduser().resolve()
    artifact_root = Path(artifact_root).expanduser().resolve()

    dataset = load_dataset(str(data_root))
    metadata = dataset.metadata
    truth_all = pd.read_csv(data_root / "dev_truth.csv")

    cached: dict[str, CachedSpeciesInputs] = {}
    for species in species_names:
        scored_path = artifact_root / species / "calibration" / "scored_pairs.parquet"
        scored = pd.read_parquet(scored_path)
        truth = truth_all[truth_all["dataset"] == species].copy()
        cached[species] = CachedSpeciesInputs(
            species=species,
            pair_tt=scored[scored["collection"] == "tt"].reset_index(drop=True),
            pair_tg=scored[scored["collection"] == "tg"].reset_index(drop=True),
            test_meta=get_species_meta(metadata, species, "test"),
            train_meta=(
                get_species_meta(metadata, species, "train")
                if species in SPECIES_WITH_TRAIN
                else pd.DataFrame()
            ),
            truth=truth.reset_index(drop=True),
        )
    return cached


def aggregate_seed_results(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed candidate evaluations into robust summary metrics."""
    if not seed_results:
        return {}

    out: dict[str, Any] = {
        "seed_results": seed_results,
        "leiden_seeds": [int(row["leiden_seed"]) for row in seed_results],
        "leiden_seed_count": int(len(seed_results)),
        "truth_rows": float(seed_results[0].get("truth_rows", 0.0)),
    }

    score_keys = [
        "ari_mean",
        *[f"ari_{species}" for species in ALL_SPECIES],
    ]
    for key in score_keys:
        values = [float(row[key]) for row in seed_results if key in row]
        if not values:
            continue
        out[key] = float(np.median(values))
        out[f"{key}_min"] = float(min(values))
        out[f"{key}_max"] = float(max(values))

    count_keys = [
        *[f"n_clusters_{species}" for species in ALL_SPECIES],
        *[f"attached_components_{species}" for species in ALL_SPECIES],
    ]
    for key in count_keys:
        values = [int(row[key]) for row in seed_results if key in row]
        if not values:
            continue
        out[key] = int(round(float(np.median(values))))
        out[f"{key}_min"] = int(min(values))
        out[f"{key}_max"] = int(max(values))

    return out


def evaluate_candidate(
    candidate: dict[str, Any],
    candidate_index: int,
    *,
    base_cfgs: dict[str, dict[str, Any]],
    cached_inputs: dict[str, CachedSpeciesInputs],
    config_path: Path | str,
    data_root: Path | str,
    artifact_root: Path | str,
    leiden_seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate one threshold candidate against cached dev artifacts."""
    result: dict[str, Any] = {
        "timestamp_utc": utc_now(),
        "candidate_index": int(candidate_index),
        "candidate_name": str(
            candidate.get("name")
            or candidate.get("id")
            or f"candidate_{candidate_index:03d}"
        ),
        "candidate": candidate,
        "config_path": str(Path(config_path).expanduser().resolve()),
        "data_root": str(Path(data_root).expanduser().resolve()),
        "artifact_root": str(Path(artifact_root).expanduser().resolve()),
    }

    seed_values = list(leiden_seeds or []) or [None]
    effective_config: dict[str, dict[str, Any]] = {}
    seed_results: list[dict[str, Any]] = []

    sweep_start = time.perf_counter()
    for seed in seed_values:
        seed_result: dict[str, Any] = {}
        if seed is not None:
            seed_result["leiden_seed"] = int(seed)
        scores: list[float] = []
        truth_rows = 0

        for species, inputs in cached_inputs.items():
            cfg = build_effective_species_config(base_cfgs, candidate, species)
            effective_config.setdefault(species, dict(cfg))
            eval_cfg = dict(cfg)
            if (
                seed is not None
                and eval_cfg.get("cluster_method", "leiden") == "leiden"
            ):
                eval_cfg["leiden_seed"] = int(seed)

            comp_labels = cluster_test_pairs(
                inputs.pair_tt, len(inputs.test_meta), eval_cfg
            )
            comp_attach = (
                attach_components_to_known(
                    comp_labels, inputs.pair_tg, inputs.train_meta, eval_cfg
                )
                if len(inputs.train_meta) and len(inputs.pair_tg)
                else {}
            )
            preds = make_submission_labels(
                species=species,
                test_meta=inputs.test_meta,
                comp_labels=comp_labels,
                train_meta=inputs.train_meta,
                comp_attach=comp_attach,
            )

            seed_result[f"n_clusters_{species}"] = int(pd.Series(comp_labels).nunique())
            seed_result[f"attached_components_{species}"] = int(len(comp_attach))

            if len(inputs.truth):
                merged = inputs.truth.merge(preds, on="image_id", how="left")
                if merged["cluster"].isna().any():
                    raise ValueError(
                        f"Missing predictions for dev truth rows in {species}"
                    )
                score = float(compute_ari(merged["true_identity"], merged["cluster"]))
                seed_result[f"ari_{species}"] = score
                scores.append(score)
                truth_rows += int(len(merged))

        seed_result["truth_rows"] = float(truth_rows)
        seed_result["ari_mean"] = float(sum(scores) / len(scores)) if scores else 0.0
        seed_results.append(seed_result)

    result["effective_config"] = effective_config
    result.update(aggregate_seed_results(seed_results))
    result["eval_wall_s"] = round(time.perf_counter() - sweep_start, 6)
    return result


def result_to_row(result: dict[str, Any]) -> dict[str, Any]:
    """Flatten a result into a stable CSV row."""
    row: dict[str, Any] = {
        "timestamp_utc": result["timestamp_utc"],
        "candidate_index": result["candidate_index"],
        "candidate_name": result["candidate_name"],
        "ari_mean": result["ari_mean"],
        "ari_mean_min": result.get("ari_mean_min", ""),
        "ari_mean_max": result.get("ari_mean_max", ""),
        "eval_wall_s": result["eval_wall_s"],
        "truth_rows": result["truth_rows"],
        "leiden_seed_count": result.get("leiden_seed_count", ""),
        "leiden_seeds_json": json.dumps(result.get("leiden_seeds", [])),
        "config_path": result["config_path"],
        "data_root": result["data_root"],
        "artifact_root": result["artifact_root"],
    }

    for species in ALL_SPECIES:
        row[f"ari_{species}"] = result.get(f"ari_{species}", "")
        row[f"ari_{species}_min"] = result.get(f"ari_{species}_min", "")
        row[f"ari_{species}_max"] = result.get(f"ari_{species}_max", "")
        row[f"eval_s_{species}"] = result.get(f"eval_s_{species}", "")
        row[f"n_clusters_{species}"] = result.get(f"n_clusters_{species}", "")
        row[f"n_clusters_{species}_min"] = result.get(f"n_clusters_{species}_min", "")
        row[f"n_clusters_{species}_max"] = result.get(f"n_clusters_{species}_max", "")
        row[f"attached_components_{species}"] = result.get(
            f"attached_components_{species}", ""
        )
        row[f"attached_components_{species}_min"] = result.get(
            f"attached_components_{species}_min", ""
        )
        row[f"attached_components_{species}_max"] = result.get(
            f"attached_components_{species}_max", ""
        )

        cfg = (result.get("effective_config", {}) or {}).get(species, {}) or {}
        for key in TUNABLE_KEYS:
            row[f"{species}.{key}"] = cfg.get(key, "")

    row["candidate_json"] = json.dumps(result["candidate"], sort_keys=True)
    row["effective_config_json"] = json.dumps(
        result.get("effective_config", {}), sort_keys=True
    )
    row["seed_results_json"] = json.dumps(
        result.get("seed_results", []), sort_keys=True
    )
    return row


def append_results(results_path: Path | str, results: Iterable[dict[str, Any]]) -> None:
    """Append sweep results to JSONL or CSV."""
    path = Path(results_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    results = list(results)
    if not results:
        return

    if path.suffix.lower() == ".csv":
        rows = [result_to_row(result) for result in results]
        file_exists = path.exists() and path.stat().st_size > 0
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if not file_exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return

    with open(path, "a") as f:
        for result in results:
            f.write(json.dumps(result, sort_keys=True) + "\n")


def write_best_config(
    config_path: Path | str,
    candidate: dict[str, Any],
    output_path: Path | str,
) -> None:
    """Write a concrete YAML config for the best candidate."""
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}
    raw.setdefault("defaults", {})
    raw.setdefault("species", {})
    raw["defaults"].update(candidate.get("defaults", {}) or {})
    for species, overrides in (candidate.get("species", {}) or {}).items():
        raw["species"].setdefault(species, {})
        raw["species"][species].update(overrides or {})

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)


def run_threshold_sweep(
    *,
    data_root: Path | str,
    artifact_root: Path | str,
    config_path: Path | str,
    candidates_jsonl: Path | str,
    results_path: Path | str | None = None,
    summary_path: Path | str | None = None,
    best_config_out: Path | str | None = None,
    leiden_seeds: str | Sequence[int] | None = None,
    primary_metric: str = "ari_mean",
) -> dict[str, Any]:
    """Evaluate all candidates and return the best result summary."""
    candidates = load_candidates(candidates_jsonl)
    base_cfgs = load_base_species_configs(config_path)
    cached_inputs = load_cached_inputs(data_root, artifact_root)
    parsed_seeds = parse_leiden_seeds(leiden_seeds)

    results = [
        evaluate_candidate(
            candidate,
            idx,
            base_cfgs=base_cfgs,
            cached_inputs=cached_inputs,
            config_path=config_path,
            data_root=data_root,
            artifact_root=artifact_root,
            leiden_seeds=parsed_seeds,
        )
        for idx, candidate in enumerate(candidates)
    ]
    if not all(primary_metric in result for result in results):
        raise KeyError(
            f"Primary metric '{primary_metric}' missing from one or more results"
        )
    best = max(
        results,
        key=lambda result: (
            float(result[primary_metric]),
            float(result.get("ari_mean", 0.0)),
            -float(result["eval_wall_s"]),
        ),
    )

    if results_path is not None:
        append_results(results_path, results)
    if best_config_out is not None:
        write_best_config(config_path, best["candidate"], best_config_out)

    summary = {
        "timestamp_utc": utc_now(),
        "candidates_evaluated": len(results),
        "candidates_path": str(Path(candidates_jsonl).expanduser().resolve()),
        "results_path": (
            str(Path(results_path).expanduser().resolve()) if results_path else ""
        ),
        "best_config_path": (
            str(Path(best_config_out).expanduser().resolve()) if best_config_out else ""
        ),
        "leiden_seeds": parsed_seeds,
        "primary_metric": primary_metric,
        "best": best,
    }
    if summary_path is not None:
        out = Path(summary_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
    return summary
