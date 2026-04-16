"""Submission label generation, CSV writer, ARI evaluator.

Stage 6 (per-species) + stage 7 (global merge). Turns component labels
into competition-format ``cluster_{species}_{id}`` strings.

::

    ClusterSpecies
         │
         ├─► labels.npy                (component id per test image)
         └─► comp_attach.json          (component_id -> train_identity)
                     │
                     ▼
        BuildSpeciesSubmission
                     │
                     ▼
        make_submission_labels(species, test_meta, labels, train_meta, attach)
        ─ components attached to a known ID inherit that ID's numeric cid
        ─ unattached components get a fresh cid starting at len(known_ids)
        ─ label format: f"cluster_{species}_{cid}"
                     │
                     ▼
        {species}/submission/species_submission.csv
                     │
                     ▼
        MergeSubmission (one task per run; depends on every species)
                     │
                     ▼
        {artifact_root}/submission/submission.csv   ← the file you upload

Evaluation
----------
:func:`compute_ari` wraps sklearn's ``adjusted_rand_score``; the
competition metric is ARI between predicted labels and held-out ground
truth.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import luigi

from ..data import get_species_meta, load_dataset
from .base import BaseTask, ALL_SPECIES
from .clustering import ClusterSpecies


def make_submission_labels(
    species: str,
    test_meta: pd.DataFrame,
    comp_labels: np.ndarray,
    train_meta: pd.DataFrame,
    comp_attach: Dict[int, str],
) -> pd.DataFrame:
    """Map components to competition-format labels.

    Components attached to a known training identity inherit its label.
    Unattached components get ``cluster_{species}_{cid}`` where ``cid`` is
    assigned after the known IDs (so namespaces don't collide).
    """
    known_ids: List[str] = []
    if len(train_meta):
        known_ids = sorted(train_meta["identity"].dropna().unique().tolist())
    known_to_cid = {ident: idx for idx, ident in enumerate(known_ids)}

    novel_comp_ids = sorted(set(comp_labels.tolist()) - set(comp_attach.keys()))
    next_id = len(known_to_cid)
    novel_to_cid = {comp: next_id + k for k, comp in enumerate(novel_comp_ids)}

    final_cluster = []
    for comp in comp_labels:
        if comp in comp_attach:
            cid = known_to_cid[comp_attach[comp]]
        else:
            cid = novel_to_cid[int(comp)]
        final_cluster.append(f"cluster_{species}_{cid}")

    return pd.DataFrame(
        {
            "image_id": test_meta["image_id"].values,
            "cluster": final_cluster,
        }
    )


def write_submission(
    output_path: str,
    preds: pd.DataFrame,
    sample_submission_path: str | None = None,
) -> None:
    """Write the competition-format submission CSV.

    If ``sample_submission_path`` is given, missing ``image_id`` rows are
    filled with ``cluster_error_0`` to preserve the submission schema. Writes
    the parent directory if it doesn't already exist.
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if sample_submission_path is not None:
        sample = pd.read_csv(sample_submission_path)
        pred_map = dict(zip(preds["image_id"], preds["cluster"], strict=True))
        sample["cluster"] = sample["image_id"].map(pred_map).fillna("cluster_error_0")
        sample.to_csv(output_path, index=False)
    else:
        preds[["image_id", "cluster"]].to_csv(output_path, index=False)


def compute_ari(labels_true: Iterable[Any], labels_pred: Iterable[Any]) -> float:
    """Adjusted Rand Index; safely factorises string labels."""
    y_true = pd.factorize(pd.Series(list(labels_true)).astype(str))[0]
    y_pred = pd.factorize(pd.Series(list(labels_pred)).astype(str))[0]
    return float(adjusted_rand_score(y_true, y_pred))


# ---------------------------------------------------------------------------
# Luigi tasks (Phase B stubs).
# ---------------------------------------------------------------------------


class BuildSpeciesSubmission(BaseTask):
    """Assemble one species' submission frame from its cluster labels."""

    def requires(self):
        return ClusterSpecies(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
            limit=self.limit,
        )

    def output(self):
        return self.output_path("submission", "species_submission.csv")

    def run(self):
        cluster_task = self.requires()
        cluster_outs = cluster_task.output()
        comp_labels = np.load(cluster_outs["labels"].path)
        with open(cluster_outs["attach"].path) as f:
            raw_attach = json.load(f)
        comp_attach = {int(k): str(v) for k, v in raw_attach.items()}

        dataset = load_dataset(str(self.data_root))
        meta = dataset.metadata.copy()
        sp_test = get_species_meta(
            meta, str(self.species), "test", limit=int(self.limit)
        )
        sp_train = (
            get_species_meta(meta, str(self.species), "train", limit=int(self.limit))
            if cluster_task.has_train
            else pd.DataFrame()
        )

        preds = make_submission_labels(
            species=str(self.species),
            test_meta=sp_test,
            comp_labels=comp_labels,
            train_meta=sp_train,
            comp_attach=comp_attach,
        )

        out_path = self.output().path
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        preds.to_csv(out_path, index=False)


class MergeSubmission(luigi.Task):
    """Concatenate per-species submissions into the final ``submission.csv``."""

    data_root = luigi.Parameter()
    artifact_root = luigi.Parameter(default="artifacts")
    config_path = luigi.Parameter(default="")
    limit = luigi.IntParameter(default=0)

    def requires(self):
        return [
            BuildSpeciesSubmission(
                species=sp,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
            )
            for sp in ALL_SPECIES
        ]

    def output(self):
        return luigi.LocalTarget(
            os.path.join(str(self.artifact_root), "submission.csv")
        )

    def run(self):
        parts: List[pd.DataFrame] = []
        for dep in self.requires():
            parts.append(pd.read_csv(dep.output().path))
        preds = pd.concat(parts, ignore_index=True)

        sample_path = os.path.join(str(self.data_root), "sample_submission.csv")
        out_path = self.output().path
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        write_submission(
            out_path,
            preds,
            sample_submission_path=sample_path if os.path.exists(sample_path) else None,
        )
