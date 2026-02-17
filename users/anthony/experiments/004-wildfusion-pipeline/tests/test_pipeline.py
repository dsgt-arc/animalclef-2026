"""Tests for the WildFusion clustering pipeline (no GPU required)."""

import numpy as np
import pandas as pd

from wildfusion_pipeline.tasks.cluster import cluster_similarity, gallery_match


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
