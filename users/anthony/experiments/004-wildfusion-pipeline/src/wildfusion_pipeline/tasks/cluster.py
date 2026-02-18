"""Gallery matching and clustering task."""

import pickle
import numpy as np
import pandas as pd
import luigi
from pathlib import Path
from hdbscan import HDBSCAN

from .base import BaseTask
from .similarity import ComputeFusedSimilarity


def gallery_match(sim_test_db, db_identities, threshold=0.5):
    """Assign test images to known identities via gallery matching.

    Args:
        sim_test_db: [n_test, n_db] similarity matrix (test vs database).
        db_identities: array of identity labels for each database image.
        threshold: minimum calibrated score to accept a match.

    Returns:
        matched_labels: dict mapping test index -> identity string.
        unmatched_indices: array of test indices with no confident match.
    """
    best_idx = np.argmax(sim_test_db, axis=1)
    best_score = sim_test_db[np.arange(len(sim_test_db)), best_idx]

    matched_labels = {}
    unmatched = []
    for i in range(len(sim_test_db)):
        if best_score[i] >= threshold:
            matched_labels[i] = str(db_identities[best_idx[i]])
        else:
            unmatched.append(i)
    return matched_labels, np.array(unmatched)


def cluster_similarity(sim, min_cluster_size=2):
    """HDBSCAN clustering from a similarity matrix."""
    sim_clipped = np.clip(sim, 0, None)
    mx = sim_clipped.max()
    if mx == 0:
        return np.arange(len(sim))
    dist = (mx - sim_clipped) / mx
    np.fill_diagonal(dist, 0.0)
    labels = HDBSCAN(
        metric="precomputed",
        min_cluster_size=min_cluster_size,
        allow_single_cluster=True,
    ).fit_predict(dist)
    # assign singleton clusters to noise points
    neg = np.where(labels == -1)[0]
    next_label = labels.max() + 1 if labels.max() >= 0 else 0
    labels[neg] = np.arange(next_label, next_label + len(neg))
    return labels


class GalleryMatchAndCluster(BaseTask):
    """Gallery match against known identities, then HDBSCAN-cluster unmatched.

    For species without training data, performs pure discovery clustering.
    Outputs a per-species submission CSV.
    """

    threshold = luigi.FloatParameter(
        default=0.5, description="Gallery matching threshold"
    )
    min_cluster_size = luigi.IntParameter(
        default=2, description="HDBSCAN min cluster size"
    )
    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")
    num_shards = luigi.IntParameter(default=1, description="Number of scoring shards")

    def requires(self):
        return ComputeFusedSimilarity(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            shortlist_B=self.shortlist_B,
            num_shards=self.num_shards,
        )

    def output(self):
        t = float(self.threshold)
        mcs = int(self.min_cluster_size)
        B = int(self.shortlist_B)
        ns = int(self.num_shards)
        return self.output_path("results", f"submission_t{t}_mcs{mcs}_B{B}_ns{ns}.csv")

    def run(self):
        inputs = self.input()

        with open(inputs["metadata"].path, "rb") as f:
            meta = pickle.load(f)

        image_ids = meta["test_image_ids"]
        sim_test_test = np.load(inputs["test_test"].path)
        results = []

        # Step 1: gallery match against known identities (if training data exists)
        if self.has_train:
            sim_test_train = np.load(inputs["test_train"].path)
            db_identities = meta["train_identities"]
            matched, unmatched_idx = gallery_match(
                sim_test_train, db_identities, threshold=float(self.threshold)
            )
            for i, identity in matched.items():
                results.append(
                    {
                        "image_id": image_ids[i],
                        "cluster": f"cluster_{self.species}_{identity}",
                    }
                )
        else:
            unmatched_idx = np.arange(len(image_ids))

        # Step 2: cluster unmatched (or all) images via test-vs-test similarity
        if len(unmatched_idx) > 0:
            sim_unmatched = sim_test_test[np.ix_(unmatched_idx, unmatched_idx)]
            labels = cluster_similarity(
                sim_unmatched, min_cluster_size=int(self.min_cluster_size)
            )
            prefix = (
                f"cluster_{self.species}_new_"
                if self.has_train
                else f"cluster_{self.species}_"
            )
            for j, idx in enumerate(unmatched_idx):
                results.append(
                    {
                        "image_id": image_ids[idx],
                        "cluster": f"{prefix}{labels[j]}",
                    }
                )

        df = pd.DataFrame(results)
        Path(self.output().path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output().path, index=False)
