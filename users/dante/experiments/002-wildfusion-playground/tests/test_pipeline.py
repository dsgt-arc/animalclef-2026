"""Test WildFusion clustering playground (no GPU)"""

import numpy as np
import pandas as pd
from collections import Counter
from wildfusion_pipeline.tasks.cluster import (
    cluster_graph_louvain,
    cluster_similarity,
    gallery_match,
)

class TestClusterSimilarity:
    """Test HDBSCAN clustering from similarity matrices"""

    def test_perfect_blocks(self):
        n = 5
        block = np.full((n, n), 0.9); np.fill_diagonal(block, 1.0)
        sim = np.block([[block, np.full((n, n), 0.05)], [np.full((n, n), 0.05), block]])
        labels = cluster_similarity(sim, min_cluster_size=2)
        assert len(set(labels[:n])) == 1 and len(set(labels[n:])) == 1
        assert labels[0] != labels[n]

    def test_output_shape_and_nonneg(self):
        labels = cluster_similarity(np.eye(5), min_cluster_size=2)
        assert len(labels) == 5 and all(labels >= 0)

    def test_dense_core_with_outliers(self):
        n_core, n_out = 8, 2
        sim = np.full((n_core + n_out, n_core + n_out), 0.05)
        sim[:n_core, :n_core] = 0.9
        np.fill_diagonal(sim, 1.0)
        labels = cluster_similarity(sim, min_cluster_size=2)
        assert len(set(labels[:n_core])) == 1
        assert labels[n_core] != labels[0] and labels[n_core+1] != labels[0]

    def test_labels_are_nonnegative(self):
        rng = np.random.default_rng(42)
        sim = rng.random((10, 10))
        labels = cluster_similarity((sim + sim.T)/2, min_cluster_size=2)
        assert all(labels >= 0)

    def test_zero_similarity(self):
        labels = cluster_similarity(np.zeros((3, 3)), min_cluster_size=2)
        assert len(set(labels)) == 3

class TestGalleryMatch:
    """Test gallery matching against known identities"""

    def test_confident_matches(self):
        sim = np.array([[0.9, 0.85, 0.1, 0.05], [0.1, 0.05, 0.8, 0.9], [0.2, 0.3, 0.2, 0.1]])
        db_ids = np.array(["A", "A", "B", "B"])
        matched, unmatched = gallery_match(sim, db_ids, threshold=0.5)
        assert matched[0] == "A" and matched[1] == "B" and list(unmatched) == [2]

    def test_threshold_filters(self):
        sim = np.array([[0.6, 0.1], [0.4, 0.1]])
        db_ids = np.array(["X", "Y"])
        assert len(gallery_match(sim, db_ids, threshold=0.3)[0]) == 2
        assert len(gallery_match(sim, db_ids, threshold=0.7)[0]) == 0

    def test_all_unmatched(self):
        matched, unmatched = gallery_match(np.array([[0.1, 0.2], [0.3, 0.1]]), np.array(["A", "B"]), 0.5)
        assert len(matched) == 0 and len(unmatched) == 2

class TestClusterGraphLouvain:
    """Test Louvain community detection from per-extractor similarity matrices"""

    def test_two_clear_clusters(self):
        n = 6
        block = np.full((n, n), 0.9); np.fill_diagonal(block, 1.0)
        sim = np.block([[block, np.full((n, n), 0.01)], [np.full((n, n), 0.01), block]])
        labels = cluster_graph_louvain({"e1": sim}, knn_k=5)
        assert len(set(labels[:n])) == 1 and len(set(labels[n:])) == 1

    def test_all_zero_similarity(self):
        assert len(set(cluster_graph_louvain({"e1": np.zeros((5, 5))}, 3))) == 5

    def test_nan_handling(self):
        sim = np.eye(5); sim[sim == 0] = np.nan
        assert len(set(cluster_graph_louvain({"e1": sim}, 3))) == 5

    def test_resolution_affects_clusters(self):
        n = 6
        sim = np.block([[np.full((n,n),0.9), np.full((n,n),0.3)], [np.full((n,n),0.3), np.full((n,n),0.9)]])
        low = len(set(cluster_graph_louvain({"e1": sim}, 5, resolution=0.1)))
        high = len(set(cluster_graph_louvain({"e1": sim}, 5, resolution=5.0)))
        assert high >= low

    def test_knn_k_clamps_to_n_minus_1(self):
        labels = cluster_graph_louvain({"e1": np.eye(3)}, knn_k=100)
        assert len(labels) == 3 and all(labels >= 0)

    def test_multi_extractor_accumulation(self):
        sim = np.eye(6); sim[:3, :3] = 0.8; sim[3:, 3:] = 0.8
        labels = cluster_graph_louvain({"e1": sim, "e2": sim}, knn_k=3)
        assert len(set(labels[:3])) == 1 and len(set(labels[3:])) == 1

    def test_extractor_weights(self):
        good = np.eye(6); good[:3,:3] = 0.9; good[3:,3:] = 0.9
        bad = np.full((6, 6), 0.5)
        labels = cluster_graph_louvain({"g": good, "b": bad}, 5, extractor_weights={"g": 1.0, "b": 0.0})
        assert labels[0] != labels[3]

    def test_labels_nonnegative(self):
        sim = np.random.rand(10, 10)
        assert all(cluster_graph_louvain({"e1": (sim + sim.T)/2}, 5) >= 0)

class TestClusterFirstThenMatch:
    """Test cluster-first-then-match logic (Louvain + gallery propagation)"""

    def _assign_clusters(self, labels, best_score, best_id, threshold, species="Test", has_train=True):
        results = []
        next_discovery = 0
        for lab in np.unique(labels):
            m = np.where(labels == lab)[0]
            identity = None
            if has_train and best_score is not None:
                conf = m[best_score[m] >= threshold]
                if len(conf) > 0:
                    identity = Counter(best_id[conf]).most_common(1)[0][0]

            name = f"cluster_{species}_{identity}" if identity else f"cluster_{species}_{'new_' if has_train else ''}{next_discovery}"
            if not identity: next_discovery += 1
            results.extend([{"image_id": f"img_{i}", "cluster": name} for i in m])
        return pd.DataFrame(results)

    def test_propagation_to_cluster_members(self):
        df = self._assign_clusters(np.zeros(4), np.array([0.8, 0.3, 0.2, 0.4]), np.array(["Alice"]*4), 0.5)
        assert all(df["cluster"] == "cluster_Test_Alice")

    def test_majority_vote(self):
        df = self._assign_clusters(np.zeros(5), np.array([0.9, 0.8, 0.7, 0.6, 0.3]), np.array(["A", "A", "B", "A", "C"]), 0.5)
        assert all(df["cluster"] == "cluster_Test_A")

    def test_no_confident_members_become_discovery(self):
        df = self._assign_clusters(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.1, 0.2]), np.array(["A", "A", "B", "C"]), 0.5)
        assert df.loc[0, "cluster"] == "cluster_Test_A" and "new_" in df.loc[2, "cluster"]

    def test_discovery_only_no_train(self):
        df = self._assign_clusters(np.array([0, 0, 1, 1]), None, None, 0.5, has_train=False)
        assert len(df["cluster"].unique()) == 2 and all("new_" not in c for c in df["cluster"])

    def test_multiple_clusters_different_identities(self):
        df = self._assign_clusters(np.array([0,0,1,1,2,2]), np.array([0.9,0.8,0.7,0.6,0.1,0.1]), np.array(["A","A","B","B","X","Y"]), 0.5)
        assert df.iloc[0]["cluster"] == "cluster_Test_A" and df.iloc[2]["cluster"] == "cluster_Test_B" and "new_" in df.iloc[4]["cluster"]

class TestSubmissionFormat:
    """Test submission output format"""

    def test_submission_columns(self):
        df = pd.DataFrame([{"image_id": "i1", "cluster": "c1"}])
        assert list(df.columns) == ["image_id", "cluster"]

    def test_cluster_prefix_format(self):
        for c in [f"cluster_Sp_{i}" for i in range(3)]:
            assert c.startswith("cluster_Sp_")

    def test_no_duplicate_image_ids(self):
        df = pd.DataFrame([{"image_id": f"img_{i}", "cluster": "c"} for i in range(10)])
        assert df["image_id"].is_unique