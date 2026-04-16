"""Submission label generation, CSV writer, ARI evaluator.

Pure helpers are covered by unit tests. ``BuildSpeciesSubmission`` and
``MergeSubmission`` are Phase B stubs.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import luigi

from .base import BaseTask, ALL_SPECIES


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
        pred_map = dict(zip(preds["image_id"], preds["cluster"]))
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
        from .clustering import ClusterSpecies

        return ClusterSpecies(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
        )

    def output(self):
        return self.output_path("submission", "species_submission.csv")

    def run(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "BuildSpeciesSubmission.run() will be implemented in Phase B. "
            "See openspec/changes/promote-pipeline-package/tasks.md section 9."
        )


class MergeSubmission(luigi.Task):
    """Concatenate per-species submissions into the final ``submission.csv``."""

    data_root = luigi.Parameter()
    artifact_root = luigi.Parameter(default="artifacts")
    config_path = luigi.Parameter(default="")

    def requires(self):
        return [
            BuildSpeciesSubmission(
                species=sp,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
            )
            for sp in ALL_SPECIES
        ]

    def output(self):
        return luigi.LocalTarget(
            os.path.join(str(self.artifact_root), "submission.csv")
        )

    def run(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "MergeSubmission.run() will be implemented in Phase B. "
            "See openspec/changes/promote-pipeline-package/tasks.md section 9."
        )
