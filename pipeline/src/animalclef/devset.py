"""Principled dev-set construction and dev-run evaluation helpers.

The competition test split has no labels, which makes fast local ARI iteration
impossible. This module builds a small derived data root that:

- keeps all four species in the end-to-end Luigi pipeline,
- derives labeled dev test rows from the original labeled train splits for the
  three known-ID species,
- preserves open-set structure by mixing known and unknown dev identities, and
- falls back to deterministic image sampling for TexasHornedLizards, whose
  public data has no labels at all.

The derived root contains:

- ``metadata.csv``          — pipeline-facing metadata (test identities blanked)
- ``sample_submission.csv`` — only the dev test image_ids
- ``dev_truth.csv``         — held-out labels for ARI evaluation
- ``dev_manifest.json``     — split summary / provenance
- ``images -> <source>/images`` symlink
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable

import pandas as pd

LABELED_SPECIES: tuple[str, ...] = (
    "LynxID2025",
    "SalamanderID2025",
    "SeaTurtleID2022",
)
DISCOVERY_ONLY_SPECIES: tuple[str, ...] = ("TexasHornedLizards",)
DEFAULT_FRACTION = 0.10
DEFAULT_SEED = 42
DEFAULT_KNOWN_FRAC = 0.60
DEFAULT_MIN_IDENTITIES = 8
DEFAULT_TEXAS_IMAGE_FRACTION = 0.10


def _stable_key(value: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{value}".encode("utf-8")).hexdigest()


def deterministic_order(values: Iterable[str], seed: int) -> list[str]:
    vals = [str(v) for v in values]
    return sorted(vals, key=lambda v: (_stable_key(v, seed), v))


def identity_size_bucket(n_images: int) -> str:
    """Classify an identity's image count into a size-bucket label."""
    n = int(n_images)
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 5:
        return "3-5"
    if n <= 10:
        return "6-10"
    if n <= 20:
        return "11-20"
    return "21+"


def allocate_group_quota(group_sizes: Dict[str, int], total: int) -> Dict[str, int]:
    """Allocate ``total`` picks across named groups approximately proportionally.

    Non-empty groups receive at least one pick when possible.
    """
    nonempty = {k: int(v) for k, v in group_sizes.items() if int(v) > 0}
    if total <= 0 or not nonempty:
        return {k: 0 for k in group_sizes}

    total = min(int(total), sum(nonempty.values()))
    quotas = {k: 0 for k in group_sizes}

    if total >= len(nonempty):
        for key in nonempty:
            quotas[key] = 1
        remaining = total - len(nonempty)
    else:
        ordered = sorted(nonempty.items(), key=lambda kv: (-kv[1], kv[0]))
        for key, _ in ordered[:total]:
            quotas[key] = 1
        return quotas

    denom = sum(nonempty.values())
    extras: list[tuple[float, str]] = []
    for key, size in nonempty.items():
        raw = remaining * size / denom if denom else 0.0
        add = min(size - quotas[key], int(math.floor(raw)))
        quotas[key] += add
        extras.append((raw - math.floor(raw), key))

    assigned = sum(quotas.values())
    need = total - assigned
    if need > 0:
        spare_order = sorted(extras, key=lambda x: (-x[0], x[1]))
        for _, key in spare_order:
            if need <= 0:
                break
            if quotas[key] < nonempty[key]:
                quotas[key] += 1
                need -= 1

    return quotas


def stratified_identity_sample(
    counts: pd.Series,
    *,
    total: int,
    seed: int,
) -> list[str]:
    """Deterministically sample identities while preserving image-count strata."""
    if len(counts) == 0 or total <= 0:
        return []

    counts = counts.sort_index()
    bucket_map = counts.map(identity_size_bucket)
    group_sizes = bucket_map.value_counts().to_dict()
    quotas = allocate_group_quota(group_sizes, min(int(total), len(counts)))

    selected: list[str] = []
    for bucket in sorted(group_sizes):
        ids = counts.index[bucket_map == bucket].tolist()
        ordered = deterministic_order(ids, seed + sum(ord(c) for c in bucket))
        selected.extend(ordered[: quotas.get(bucket, 0)])

    return selected


def split_identity_rows(
    identity_rows: pd.DataFrame,
    *,
    seed: int,
    test_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one identity into train/test with at least one row on each side."""
    if len(identity_rows) < 2:
        raise ValueError("Known identities must have at least 2 images")

    ordered_ids = deterministic_order(identity_rows["image_id"].astype(str), seed)
    rank = {str(image_id): idx for idx, image_id in enumerate(ordered_ids)}
    ordered = (
        identity_rows.assign(
            _order=identity_rows["image_id"].astype(str).map(rank),
        )
        .sort_values(["_order", "date", "image_id", "path"], na_position="last")
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    n_total = len(ordered)
    n_test = max(1, int(round(n_total * float(test_frac))))
    n_test = min(n_total - 1, n_test)
    test_rows = ordered.iloc[:n_test].copy()
    train_rows = ordered.iloc[n_test:].copy()
    return train_rows, test_rows


def build_labeled_species_dev_split(
    metadata: pd.DataFrame,
    species: str,
    *,
    fraction: float = DEFAULT_FRACTION,
    seed: int = DEFAULT_SEED,
    known_frac: float = DEFAULT_KNOWN_FRAC,
    min_identities: int = DEFAULT_MIN_IDENTITIES,
    known_test_frac: float = 0.40,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build dev train/test rows for one labeled species.

    Returns ``(pipeline_rows, truth_rows, summary)``. ``pipeline_rows`` is ready
    for ``metadata.csv`` (with test identities blanked); ``truth_rows`` retains
    held-out labels for ARI evaluation.
    """
    sp_train = metadata[
        (metadata["dataset"] == species) & (metadata["split"] == "train")
    ]
    sp_train = sp_train[sp_train["identity"].notna()].copy()
    counts = sp_train.groupby("identity")["image_id"].count().sort_index()
    if len(counts) == 0:
        raise ValueError(f"No labeled train identities for {species}")

    n_total = max(int(round(len(counts) * float(fraction))), int(min_identities))
    n_total = min(n_total, len(counts))

    eligible_known = counts[counts >= 2]
    target_known = min(
        len(eligible_known), max(1, int(round(n_total * float(known_frac))))
    )
    known_ids = stratified_identity_sample(
        eligible_known, total=target_known, seed=seed
    )

    remaining = counts.drop(index=known_ids, errors="ignore")
    unknown_target = max(0, n_total - len(known_ids))
    unknown_ids = stratified_identity_sample(
        remaining, total=unknown_target, seed=seed + 1009
    )

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for ident in known_ids:
        ident_rows = sp_train[sp_train["identity"] == ident].copy()
        tr, te = split_identity_rows(
            ident_rows, seed=seed + len(ident), test_frac=known_test_frac
        )
        train_parts.append(tr)
        test_parts.append(te)

    for ident in unknown_ids:
        ident_rows = sp_train[sp_train["identity"] == ident].copy()
        test_parts.append(ident_rows)

    train_df = (
        pd.concat(train_parts, ignore_index=True)
        if train_parts
        else sp_train.iloc[0:0].copy()
    )
    test_truth = (
        pd.concat(test_parts, ignore_index=True)
        if test_parts
        else sp_train.iloc[0:0].copy()
    )

    test_pipeline = test_truth.copy()
    test_pipeline["identity"] = pd.NA
    test_pipeline["split"] = "test"
    train_df["split"] = "train"

    pipeline_rows = pd.concat([train_df, test_pipeline], ignore_index=True)
    pipeline_rows = pipeline_rows[
        [
            "image_id",
            "identity",
            "path",
            "date",
            "orientation",
            "species",
            "split",
            "dataset",
        ]
    ]
    truth_rows = test_truth[["image_id", "identity", "dataset"]].copy()
    truth_rows = truth_rows.rename(columns={"identity": "true_identity"})
    truth_rows["eval_species"] = species
    truth_rows["eval_kind"] = truth_rows["image_id"].map(
        {
            row["image_id"]: (
                "known" if row["identity"] in set(known_ids) else "unknown"
            )
            for _, row in test_truth.iterrows()
        }
    )

    summary = {
        "species": species,
        "source_train_images": int(len(sp_train)),
        "source_train_identities": int(len(counts)),
        "selected_identities": int(len(known_ids) + len(unknown_ids)),
        "known_identities": int(len(known_ids)),
        "unknown_identities": int(len(unknown_ids)),
        "dev_train_images": int(len(train_df)),
        "dev_test_images": int(len(test_truth)),
        "identity_buckets": {
            bucket: int((counts.map(identity_size_bucket) == bucket).sum())
            for bucket in sorted({identity_size_bucket(v) for v in counts.tolist()})
        },
    }
    return pipeline_rows, truth_rows, summary


def build_lizard_dev_split(
    metadata: pd.DataFrame,
    *,
    fraction: float = DEFAULT_TEXAS_IMAGE_FRACTION,
    seed: int = DEFAULT_SEED,
    min_images: int = 16,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sample TexasHornedLizards deterministically by image, since no labels exist."""
    species = "TexasHornedLizards"
    sp_test = metadata[
        (metadata["dataset"] == species) & (metadata["split"] == "test")
    ].copy()
    n_keep = max(int(round(len(sp_test) * float(fraction))), int(min_images))
    n_keep = min(n_keep, len(sp_test))
    ordered_ids = deterministic_order(sp_test["image_id"].astype(str), seed)
    keep_ids = ordered_ids[:n_keep]
    rank = {str(image_id): idx for idx, image_id in enumerate(keep_ids)}
    out = (
        sp_test.assign(_order=sp_test["image_id"].astype(str).map(rank))
        .loc[lambda df: df["_order"].notna()]
        .sort_values(["_order", "image_id"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    out["identity"] = pd.NA
    out["split"] = "test"
    out = out[
        [
            "image_id",
            "identity",
            "path",
            "date",
            "orientation",
            "species",
            "split",
            "dataset",
        ]
    ]
    summary = {
        "species": species,
        "source_test_images": int(len(sp_test)),
        "dev_test_images": int(len(out)),
    }
    return out, summary


def build_dev_metadata(
    metadata: pd.DataFrame,
    *,
    fraction: float = DEFAULT_FRACTION,
    species_fractions: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
    known_frac: float = DEFAULT_KNOWN_FRAC,
    texas_fraction: float = DEFAULT_TEXAS_IMAGE_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    pipeline_parts: list[pd.DataFrame] = []
    truth_parts: list[pd.DataFrame] = []
    summaries: dict[str, Any] = {"species": {}}

    for idx, species in enumerate(LABELED_SPECIES):
        rows, truth, summary = build_labeled_species_dev_split(
            metadata,
            species,
            fraction=(species_fractions or {}).get(species, fraction),
            seed=seed + idx * 100,
            known_frac=known_frac,
        )
        pipeline_parts.append(rows)
        truth_parts.append(truth)
        summaries["species"][species] = summary

    texas_rows, texas_summary = build_lizard_dev_split(
        metadata,
        fraction=texas_fraction,
        seed=seed + 999,
    )
    pipeline_parts.append(texas_rows)
    summaries["species"]["TexasHornedLizards"] = texas_summary

    pipeline_meta = pd.concat(pipeline_parts, ignore_index=True)
    truth = pd.concat(truth_parts, ignore_index=True)
    summaries["totals"] = {
        "dev_train_images": int((pipeline_meta["split"] == "train").sum()),
        "dev_test_images": int((pipeline_meta["split"] == "test").sum()),
        "truth_rows": int(len(truth)),
    }
    return pipeline_meta, truth, summaries


def make_dev_root(
    source_root: Path | str,
    output_root: Path | str,
    *,
    fraction: float = DEFAULT_FRACTION,
    species_fractions: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
    known_frac: float = DEFAULT_KNOWN_FRAC,
    texas_fraction: float = DEFAULT_TEXAS_IMAGE_FRACTION,
) -> dict[str, Any]:
    """Materialize a derived dev data root with metadata, truth, and symlinks."""
    source_root = Path(source_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(source_root / "metadata.csv")
    pipeline_meta, truth, summary = build_dev_metadata(
        metadata,
        fraction=fraction,
        species_fractions=species_fractions,
        seed=seed,
        known_frac=known_frac,
        texas_fraction=texas_fraction,
    )

    pipeline_meta.to_csv(output_root / "metadata.csv", index=False)
    pd.DataFrame(
        {
            "image_id": pipeline_meta.loc[pipeline_meta["split"] == "test", "image_id"]
            .astype(str)
            .tolist(),
            "cluster": ["cluster_pending_0"]
            * int((pipeline_meta["split"] == "test").sum()),
        }
    ).to_csv(output_root / "sample_submission.csv", index=False)
    truth.sort_values(["dataset", "image_id"]).to_csv(
        output_root / "dev_truth.csv", index=False
    )

    images_link = output_root / "images"
    if images_link.exists() or images_link.is_symlink():
        if images_link.resolve() != (source_root / "images").resolve():
            images_link.unlink()
    if not images_link.exists():
        images_link.symlink_to(source_root / "images", target_is_directory=True)

    manifest = {
        "source_root": os.fspath(source_root),
        "output_root": os.fspath(output_root),
        "fraction": float(fraction),
        "seed": int(seed),
        "known_frac": float(known_frac),
        "texas_fraction": float(texas_fraction),
        "species_fractions": {
            k: float(v) for k, v in (species_fractions or {}).items()
        },
        **summary,
    }
    with open(output_root / "dev_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def compute_dev_ari(
    submission_csv: Path | str,
    truth_csv: Path | str,
) -> dict[str, float]:
    """Compute per-species and mean ARI for a dev submission."""
    from .tasks.submission import compute_ari

    preds = pd.read_csv(submission_csv)
    truth = pd.read_csv(truth_csv)
    merged = truth.merge(preds, on="image_id", how="left")
    out: dict[str, float] = {}
    species_scores = []
    for species, group in merged.groupby("dataset"):
        if group["cluster"].isna().any():
            raise ValueError(f"Missing predictions for dev truth rows in {species}")
        score = compute_ari(group["true_identity"], group["cluster"])
        out[f"ari_{species}"] = float(score)
        species_scores.append(float(score))
    out["ari_mean"] = (
        float(sum(species_scores) / len(species_scores)) if species_scores else 0.0
    )
    out["truth_rows"] = float(len(merged))
    return out
