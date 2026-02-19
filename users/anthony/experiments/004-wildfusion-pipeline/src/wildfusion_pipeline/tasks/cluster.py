"""Gallery matching and clustering task."""

import pickle
import numpy as np
import pandas as pd
import luigi
from pathlib import Path
from hdbscan import HDBSCAN

from .base import BaseTask, EXTRACTOR_NAMES
from .similarity import ComputeExtractorScores, ComputeFusedSimilarity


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


def cluster_graph_louvain(
    extractor_matrices: dict[str, np.ndarray],
    knn_k: int = 15,
    resolution: float = 1.0,
    extractor_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Build a merged kNN graph from per-extractor similarity matrices and
    cluster with Louvain community detection.

    Args:
        extractor_matrices: {extractor_name: (N, N) similarity matrix}.
        knn_k: Number of top neighbors per row to keep from each extractor.
        resolution: Louvain resolution parameter (higher → more clusters).
        extractor_weights: {extractor_name: weight}. Defaults to 1.0 for all.

    Returns:
        labels: (N,) integer cluster labels.
    """
    import networkx as nx

    if not extractor_matrices:
        raise ValueError("extractor_matrices must not be empty")

    n = next(iter(extractor_matrices.values())).shape[0]
    if n == 0:
        return np.array([], dtype=int)

    if extractor_weights is None:
        extractor_weights = {}
    k = min(knn_k, n - 1)

    G = nx.Graph()
    G.add_nodes_from(range(n))

    for ext_name, sim in extractor_matrices.items():
        w = extractor_weights.get(ext_name, 1.0)
        if w == 0:
            continue

        # Min-max normalize to [0, 1]
        sim = sim.copy()
        np.fill_diagonal(sim, 0.0)
        finite_mask = np.isfinite(sim)
        finite_vals = sim[finite_mask]
        if len(finite_vals) == 0:
            continue
        mn, mx = finite_vals.min(), finite_vals.max()
        if mx > mn:
            sim = np.where(finite_mask, (sim - mn) / (mx - mn), 0.0)
        else:
            sim = np.where(finite_mask, sim, 0.0)

        # Replace NaN with 0 (no edge)
        sim = np.where(finite_mask, sim, 0.0)
        np.fill_diagonal(sim, 0.0)

        # Select top-K neighbors per row
        for i in range(n):
            row = sim[i]
            if k >= n - 1:
                top_j = np.where(row > 0)[0]
            else:
                top_j = np.argpartition(row, -k)[-k:]
                top_j = top_j[row[top_j] > 0]
            for j in top_j:
                if i == j:
                    continue
                edge_score = w * row[j]
                if G.has_edge(i, int(j)):
                    G[i][int(j)]["weight"] += edge_score
                else:
                    G.add_edge(i, int(j), weight=edge_score)

    # Run Louvain community detection
    if G.number_of_edges() == 0:
        return np.arange(n)

    communities = nx.community.louvain_communities(
        G, weight="weight", resolution=resolution, seed=42
    )

    labels = np.full(n, -1, dtype=int)
    for cluster_id, members in enumerate(communities):
        for node in members:
            labels[node] = cluster_id

    # Isolated nodes (not in any community) become singletons
    isolated = np.where(labels == -1)[0]
    if len(isolated) > 0:
        next_label = labels.max() + 1 if labels.max() >= 0 else 0
        labels[isolated] = np.arange(next_label, next_label + len(isolated))

    return labels


class GalleryMatchAndCluster(BaseTask):
    """Gallery match against known identities, then cluster unmatched images.

    Supports two clustering methods:
    - "hdbscan": density-based clustering on the fused similarity matrix.
    - "louvain": graph-based community detection on merged per-extractor kNN graphs.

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
    cluster_method = luigi.Parameter(
        default="hdbscan", description="Clustering method: hdbscan or louvain"
    )
    knn_k = luigi.IntParameter(
        default=15, description="Top-K neighbors for Louvain kNN graph"
    )
    louvain_resolution = luigi.FloatParameter(
        default=1.0, description="Louvain resolution (higher = more clusters)"
    )
    extractor_weights = luigi.DictParameter(
        default={}, description="Per-extractor weights for Louvain graph edges"
    )

    def requires(self):
        deps = {
            "fused": ComputeFusedSimilarity(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                shortlist_B=self.shortlist_B,
                num_shards=self.num_shards,
            )
        }
        if str(self.cluster_method) == "louvain":
            for name in EXTRACTOR_NAMES:
                deps[f"extractor_{name}"] = ComputeExtractorScores(
                    species=self.species,
                    data_root=self.data_root,
                    artifact_root=self.artifact_root,
                    extractor_name=name,
                    shortlist_B=self.shortlist_B,
                    num_shards=self.num_shards,
                )
        return deps

    def output(self):
        t = float(self.threshold)
        B = int(self.shortlist_B)
        ns = int(self.num_shards)
        method = str(self.cluster_method)
        if method == "louvain":
            k = int(self.knn_k)
            r = float(self.louvain_resolution)
            return self.output_path(
                "results", f"submission_t{t}_louvain_k{k}_r{r}_B{B}_ns{ns}.csv"
            )
        else:
            mcs = int(self.min_cluster_size)
            return self.output_path(
                "results", f"submission_t{t}_mcs{mcs}_B{B}_ns{ns}.csv"
            )

    def run(self):
        inputs = self.input()
        fused_inputs = inputs["fused"]

        with open(fused_inputs["metadata"].path, "rb") as f:
            meta = pickle.load(f)

        image_ids = meta["test_image_ids"]
        method = str(self.cluster_method)

        if method == "louvain":
            results = self._run_louvain(inputs, fused_inputs, meta, image_ids)
        else:
            results = self._run_hdbscan(fused_inputs, meta, image_ids)

        df = pd.DataFrame(results)
        Path(self.output().path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output().path, index=False)

    def _run_hdbscan(self, fused_inputs, meta, image_ids):
        """Match-first-then-cluster: gallery match, then HDBSCAN on leftovers."""
        sim_test_test = np.load(fused_inputs["test_test"].path)
        results = []

        if self.has_train:
            sim_test_train = np.load(fused_inputs["test_train"].path)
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
        return results

    def _run_louvain(self, inputs, fused_inputs, meta, image_ids):
        """Cluster-first-then-match: Louvain on ALL test images, then propagate
        gallery identities to clusters via majority vote.

        1. Build per-extractor kNN graphs over ALL test images → Louvain communities.
        2. For each community, check per-image gallery scores against known IDs.
        3. If any members confidently match an identity (above threshold), take
           a majority vote and assign the entire community to that identity.
        4. Communities with no confident matches become discovery clusters.
        """
        from collections import Counter

        # Step 1: Louvain cluster ALL test images
        ext_matrices = {}
        for name in EXTRACTOR_NAMES:
            ext_input = inputs[f"extractor_{name}"]
            ext_tt = np.load(ext_input["test_test"].path)
            ext_matrices[name] = ext_tt
        weights = dict(self.extractor_weights) if self.extractor_weights else None
        labels = cluster_graph_louvain(
            ext_matrices,
            knn_k=int(self.knn_k),
            resolution=float(self.louvain_resolution),
            extractor_weights=weights,
        )

        # Step 2: Per-image gallery matching scores (if training data exists)
        if self.has_train:
            sim_test_train = np.load(fused_inputs["test_train"].path)
            db_identities = meta["train_identities"]
            best_idx = np.argmax(sim_test_train, axis=1)
            best_score = sim_test_train[np.arange(len(sim_test_train)), best_idx]
            best_identity = np.array([str(db_identities[j]) for j in best_idx])
        else:
            best_score = None

        # Step 3: Assign clusters — propagate gallery identity or mark as discovery
        results = []
        unique_labels = np.unique(labels)
        next_discovery = 0

        for lab in unique_labels:
            members = np.where(labels == lab)[0]

            assigned_identity = None
            if best_score is not None:
                # Find members that confidently match a known identity
                confident_mask = best_score[members] >= float(self.threshold)
                confident_members = members[confident_mask]
                if len(confident_members) > 0:
                    # Majority vote among confident matches
                    votes = Counter(best_identity[confident_members])
                    assigned_identity = votes.most_common(1)[0][0]

            if assigned_identity is not None:
                cluster_name = f"cluster_{self.species}_{assigned_identity}"
            else:
                prefix = (
                    f"cluster_{self.species}_new_"
                    if self.has_train
                    else f"cluster_{self.species}_"
                )
                cluster_name = f"{prefix}{next_discovery}"
                next_discovery += 1

            for idx in members:
                results.append({"image_id": image_ids[idx], "cluster": cluster_name})

        return results
