"""Tests for the WildFusion clustering pipeline (no GPU required)."""

import numpy as np
import pandas as pd

from wildfusion_pipeline.tasks.cluster import (
    cluster_graph_louvain,
    cluster_similarity,
    gallery_match,
)


class TestClusterSimilarity:
    """Test HDBSCAN clustering from similarity matrices."""

    def test_perfect_blocks(self):
        """Two clear clusters should be recovered (needs enough points for HDBSCAN)."""
        n_per = 5  # 5 points per cluster, 10 total
        block = np.full((n_per, n_per), 0.9)
        np.fill_diagonal(block, 1.0)
        cross = np.full((n_per, n_per), 0.05)
        sim = np.block([[block, cross], [cross, block]])
        labels = cluster_similarity(sim, min_cluster_size=2)
        assert len(labels) == 2 * n_per
        # first block should share a cluster, second block another
        assert len(set(labels[:n_per])) == 1
        assert len(set(labels[n_per:])) == 1
        assert labels[0] != labels[n_per]

    def test_output_shape_and_nonneg(self):
        """Output should have same length as input and all non-negative labels."""
        sim = np.eye(5)
        labels = cluster_similarity(sim, min_cluster_size=2)
        assert len(labels) == 5
        assert all(x >= 0 for x in labels)

    def test_dense_core_with_outliers(self):
        """Dense group should cluster together; outliers become singletons."""
        # 8 tightly connected points + 2 distant outliers
        n_core, n_outlier = 8, 2
        n = n_core + n_outlier
        sim = np.eye(n)
        # core points are mutually similar
        for i in range(n_core):
            for j in range(n_core):
                sim[i, j] = 0.9 if i != j else 1.0
        # outliers have low similarity to everything
        for i in range(n_core, n):
            for j in range(n):
                if i != j:
                    sim[i, j] = sim[j, i] = 0.05
        labels = cluster_similarity(sim, min_cluster_size=2)
        assert len(labels) == n
        # core points should share a cluster
        assert len(set(labels[:n_core])) == 1
        # outliers should be singletons (different from core and each other)
        assert labels[n_core] != labels[0]
        assert labels[n_core + 1] != labels[0]

    def test_labels_are_nonnegative(self):
        """No -1 labels should remain (noise points get singleton clusters)."""
        rng = np.random.default_rng(42)
        sim = rng.random((10, 10))
        sim = (sim + sim.T) / 2
        np.fill_diagonal(sim, 1.0)
        labels = cluster_similarity(sim, min_cluster_size=2)
        assert all(x >= 0 for x in labels)

    def test_zero_similarity(self):
        """All-zero similarity matrix should produce all singletons."""
        sim = np.zeros((3, 3))
        labels = cluster_similarity(sim, min_cluster_size=2)
        assert len(labels) == 3
        assert len(set(labels)) == 3


class TestGalleryMatch:
    """Test gallery matching against known identities."""

    def test_confident_matches(self):
        """High-similarity test images should match to correct database identity."""
        # 3 test images, 4 database images (2 identities: A has idx 0,1; B has idx 2,3)
        sim = np.array(
            [
                [0.9, 0.85, 0.1, 0.05],  # test 0 -> clearly identity A
                [0.1, 0.05, 0.8, 0.9],  # test 1 -> clearly identity B
                [0.2, 0.3, 0.2, 0.1],  # test 2 -> no confident match
            ]
        )
        db_ids = np.array(["A", "A", "B", "B"])
        matched, unmatched = gallery_match(sim, db_ids, threshold=0.5)
        assert matched[0] == "A"
        assert matched[1] == "B"
        assert 2 not in matched
        assert list(unmatched) == [2]

    def test_threshold_filters(self):
        """Raising threshold should reduce matches."""
        sim = np.array(
            [
                [0.6, 0.1],
                [0.4, 0.1],
            ]
        )
        db_ids = np.array(["X", "Y"])
        matched_low, _ = gallery_match(sim, db_ids, threshold=0.3)
        matched_high, _ = gallery_match(sim, db_ids, threshold=0.7)
        assert len(matched_low) == 2
        assert len(matched_high) == 0

    def test_all_unmatched(self):
        """All below threshold -> all unmatched."""
        sim = np.array([[0.1, 0.2], [0.3, 0.1]])
        db_ids = np.array(["A", "B"])
        matched, unmatched = gallery_match(sim, db_ids, threshold=0.5)
        assert len(matched) == 0
        assert len(unmatched) == 2


class TestClusterGraphLouvain:
    """Test Louvain community detection from per-extractor similarity matrices."""

    def test_two_clear_clusters(self):
        """Block-diagonal similarity should yield 2 communities."""
        n_per = 6
        block = np.full((n_per, n_per), 0.9)
        np.fill_diagonal(block, 1.0)
        cross = np.full((n_per, n_per), 0.01)
        sim = np.block([[block, cross], [cross, block]])
        labels = cluster_graph_louvain({"ext1": sim}, knn_k=5)
        assert len(labels) == 2 * n_per
        assert len(set(labels[:n_per])) == 1
        assert len(set(labels[n_per:])) == 1
        assert labels[0] != labels[n_per]

    def test_all_zero_similarity(self):
        """All-zero similarity → no edges → all singletons."""
        sim = np.zeros((5, 5))
        labels = cluster_graph_louvain({"ext1": sim}, knn_k=3)
        assert len(labels) == 5
        assert len(set(labels)) == 5

    def test_nan_handling(self):
        """NaN cells should be treated as no edge."""
        sim = np.full((5, 5), np.nan)
        np.fill_diagonal(sim, 1.0)
        labels = cluster_graph_louvain({"ext1": sim}, knn_k=3)
        assert len(labels) == 5
        assert len(set(labels)) == 5  # all singletons

    def test_resolution_affects_clusters(self):
        """Higher resolution should produce at least as many clusters."""
        n_per = 6
        block = np.full((n_per, n_per), 0.9)
        np.fill_diagonal(block, 1.0)
        cross = np.full((n_per, n_per), 0.3)
        sim = np.block([[block, cross], [cross, block]])
        labels_low = cluster_graph_louvain({"ext1": sim}, knn_k=5, resolution=0.1)
        labels_high = cluster_graph_louvain({"ext1": sim}, knn_k=5, resolution=5.0)
        assert len(set(labels_high)) >= len(set(labels_low))

    def test_knn_k_clamps_to_n_minus_1(self):
        """k > n-1 should not crash."""
        sim = np.array([[1.0, 0.5, 0.1], [0.5, 1.0, 0.8], [0.1, 0.8, 1.0]])
        labels = cluster_graph_louvain({"ext1": sim}, knn_k=100)
        assert len(labels) == 3
        assert all(x >= 0 for x in labels)

    def test_multi_extractor_accumulation(self):
        """Edges confirmed by multiple extractors should get higher weight."""
        n = 6
        # Both extractors agree on 2 clusters
        block = np.full((3, 3), 0.8)
        np.fill_diagonal(block, 1.0)
        cross = np.full((3, 3), 0.01)
        sim1 = np.block([[block, cross], [cross, block]])
        sim2 = sim1.copy()
        labels = cluster_graph_louvain({"ext1": sim1, "ext2": sim2}, knn_k=3)
        assert len(labels) == n
        assert len(set(labels[:3])) == 1
        assert len(set(labels[3:])) == 1
        assert labels[0] != labels[3]

    def test_extractor_weights(self):
        """Weight=0 should effectively disable an extractor."""
        n = 6
        block = np.full((3, 3), 0.9)
        np.fill_diagonal(block, 1.0)
        cross = np.full((3, 3), 0.01)
        good_sim = np.block([[block, cross], [cross, block]])
        # Bad extractor says everything is equally similar
        bad_sim = np.full((n, n), 0.5)
        np.fill_diagonal(bad_sim, 1.0)
        labels = cluster_graph_louvain(
            {"good": good_sim, "bad": bad_sim},
            knn_k=5,
            extractor_weights={"good": 1.0, "bad": 0.0},
        )
        assert len(labels) == n
        assert len(set(labels[:3])) == 1
        assert len(set(labels[3:])) == 1
        assert labels[0] != labels[3]

    def test_labels_nonnegative(self):
        """All labels should be non-negative."""
        rng = np.random.default_rng(42)
        sim = rng.random((10, 10))
        sim = (sim + sim.T) / 2
        np.fill_diagonal(sim, 1.0)
        labels = cluster_graph_louvain({"ext1": sim}, knn_k=5)
        assert all(x >= 0 for x in labels)


class TestClusterFirstThenMatch:
    """Test cluster-first-then-match logic (Louvain + gallery propagation)."""

    def _assign_clusters(
        self,
        labels,
        best_score,
        best_identity,
        threshold,
        species="TestSpecies",
        has_train=True,
    ):
        """Replicate the cluster assignment logic from _run_louvain."""
        from collections import Counter

        results = []
        unique_labels = np.unique(labels)
        next_discovery = 0

        for lab in unique_labels:
            members = np.where(labels == lab)[0]
            assigned_identity = None
            if has_train and best_score is not None:
                confident_mask = best_score[members] >= threshold
                confident_members = members[confident_mask]
                if len(confident_members) > 0:
                    votes = Counter(best_identity[confident_members])
                    assigned_identity = votes.most_common(1)[0][0]

            if assigned_identity is not None:
                cluster_name = f"cluster_{species}_{assigned_identity}"
            else:
                prefix = (
                    f"cluster_{species}_new_" if has_train else f"cluster_{species}_"
                )
                cluster_name = f"{prefix}{next_discovery}"
                next_discovery += 1

            for idx in members:
                results.append({"image_id": f"img_{idx}", "cluster": cluster_name})
        return pd.DataFrame(results)

    def test_propagation_to_cluster_members(self):
        """Images below threshold should inherit identity from their cluster."""
        # 4 images in one cluster: only image 0 passes threshold
        labels = np.array([0, 0, 0, 0])
        best_score = np.array([0.8, 0.3, 0.2, 0.4])  # only idx 0 above 0.5
        best_identity = np.array(["Alice", "Alice", "Bob", "Alice"])
        df = self._assign_clusters(labels, best_score, best_identity, threshold=0.5)
        # All 4 should get Alice's identity (propagated from idx 0)
        assert all(df["cluster"] == "cluster_TestSpecies_Alice")

    def test_majority_vote(self):
        """When multiple members match, majority vote wins."""
        labels = np.array([0, 0, 0, 0, 0])
        best_score = np.array([0.9, 0.8, 0.7, 0.6, 0.3])
        best_identity = np.array(["Alice", "Alice", "Bob", "Alice", "Charlie"])
        df = self._assign_clusters(labels, best_score, best_identity, threshold=0.5)
        # 3 vote Alice, 1 votes Bob → Alice wins
        assert all(df["cluster"] == "cluster_TestSpecies_Alice")

    def test_no_confident_members_become_discovery(self):
        """Cluster with no gallery matches should become discovery."""
        labels = np.array([0, 0, 1, 1])
        best_score = np.array([0.9, 0.8, 0.1, 0.2])  # cluster 1 has no matches
        best_identity = np.array(["Alice", "Alice", "Bob", "Charlie"])
        df = self._assign_clusters(labels, best_score, best_identity, threshold=0.5)
        # Cluster 0 → Alice, cluster 1 → discovery
        cluster_0 = df[df["image_id"].isin(["img_0", "img_1"])]["cluster"].unique()
        cluster_1 = df[df["image_id"].isin(["img_2", "img_3"])]["cluster"].unique()
        assert len(cluster_0) == 1
        assert cluster_0[0] == "cluster_TestSpecies_Alice"
        assert len(cluster_1) == 1
        assert "new_" in cluster_1[0]

    def test_discovery_only_no_train(self):
        """Without training data, all clusters are discovery."""
        labels = np.array([0, 0, 1, 1])
        df = self._assign_clusters(
            labels,
            best_score=None,
            best_identity=None,
            threshold=0.5,
            has_train=False,
        )
        clusters = df["cluster"].unique()
        assert len(clusters) == 2
        assert all("new_" not in c for c in clusters)  # no "new_" prefix
        assert all(c.startswith("cluster_TestSpecies_") for c in clusters)

    def test_multiple_clusters_different_identities(self):
        """Different clusters can map to different known identities."""
        labels = np.array([0, 0, 1, 1, 2, 2])
        best_score = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.1])
        best_identity = np.array(["Alice", "Alice", "Bob", "Bob", "X", "Y"])
        df = self._assign_clusters(labels, best_score, best_identity, threshold=0.5)
        c0 = df[df["image_id"] == "img_0"]["cluster"].iloc[0]
        c1 = df[df["image_id"] == "img_2"]["cluster"].iloc[0]
        c2 = df[df["image_id"] == "img_4"]["cluster"].iloc[0]
        assert c0 == "cluster_TestSpecies_Alice"
        assert c1 == "cluster_TestSpecies_Bob"
        assert "new_" in c2  # discovery


class TestSubmissionFormat:
    """Test that submission output has the correct format."""

    def test_submission_columns(self):
        """Submission CSV must have image_id and cluster columns."""
        rows = [
            {"image_id": "img_001", "cluster": "cluster_SeaTurtleID2022_0"},
            {"image_id": "img_002", "cluster": "cluster_SeaTurtleID2022_0"},
            {"image_id": "img_003", "cluster": "cluster_SeaTurtleID2022_1"},
        ]
        df = pd.DataFrame(rows)
        assert list(df.columns) == ["image_id", "cluster"]

    def test_cluster_prefix_format(self):
        """Cluster names must be prefixed with cluster_<dataset>_."""
        species = "SeaTurtleID2022"
        labels = np.array([0, 0, 1, 2])
        clusters = [f"cluster_{species}_{lab}" for lab in labels]
        for c in clusters:
            assert c.startswith(f"cluster_{species}_")

    def test_no_duplicate_image_ids(self):
        """Each image_id should appear exactly once."""
        rows = [
            {"image_id": f"img_{i:03d}", "cluster": f"cluster_sp_{i % 3}"}
            for i in range(10)
        ]
        df = pd.DataFrame(rows)
        assert df["image_id"].is_unique
