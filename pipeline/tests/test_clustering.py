"""Tests for clustering pure-logic helpers (no GPU)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from animalclef.tasks.clustering import (
    UnionFind,
    _edge_keep_mask,
    attach_components_to_known,
    cluster_test_pairs,
    cluster_test_pairs_cc,
    write_labels_and_attach,
)


class TestUnionFind:
    def test_basic_union_find(self):
        uf = UnionFind(5)
        uf.union(0, 1)
        uf.union(2, 3)
        assert uf.find(0) == uf.find(1)
        assert uf.find(2) == uf.find(3)
        assert uf.find(0) != uf.find(2)
        assert uf.find(4) == 4

    def test_idempotent_union(self):
        uf = UnionFind(3)
        uf.union(0, 1)
        uf.union(0, 1)
        root = uf.find(0)
        assert uf.find(1) == root

    def test_chained_unions_collapse(self):
        uf = UnionFind(5)
        uf.union(0, 1)
        uf.union(1, 2)
        uf.union(2, 3)
        roots = {uf.find(i) for i in range(4)}
        assert len(roots) == 1


class TestEdgeKeepMask:
    def test_core_edge_always_kept(self, tiny_pair_df, cluster_cfg):
        mask = _edge_keep_mask(tiny_pair_df, cluster_cfg)
        # p_same=0.97 >= tau_core=0.95 -> kept
        assert mask[0]
        # p_same=0.12 is below both thresholds -> dropped
        assert not mask[3]

    def test_expand_requires_support(self, tiny_pair_df, cluster_cfg):
        # Row 2: p_same=0.90 >= tau_expand=0.85, mutual_topk=1, common_nbrs=2,
        # lg_superpoint_s08=3 == min_lg_strong_matches=3 -> kept.
        mask = _edge_keep_mask(tiny_pair_df, cluster_cfg)
        assert mask[2]

    def test_expand_rejected_without_mutual_topk(self, tiny_pair_df, cluster_cfg):
        # Row 1: p_same=0.82 < tau_expand=0.85 -> rejected regardless.
        mask = _edge_keep_mask(tiny_pair_df, cluster_cfg)
        assert not mask[1]

    def test_empty_frame_returns_empty_mask(self, cluster_cfg):
        mask = _edge_keep_mask(pd.DataFrame(columns=["p_same"]), cluster_cfg)
        assert mask.shape == (0,)


class TestClusterTestPairsCC:
    def test_single_edge_merges_two(self, cluster_cfg):
        df = pd.DataFrame(
            {
                "i": [0],
                "j": [1],
                "p_same": [0.99],
                "mutual_topk": [1],
                "common_nbrs": [5],
                "lg_superpoint_s08": [10],
            }
        )
        labels = cluster_test_pairs_cc(df, n_test=3, cfg=cluster_cfg)
        assert labels[0] == labels[1]
        assert labels[2] != labels[0]

    def test_empty_pair_df_is_all_singletons(self, cluster_cfg):
        labels = cluster_test_pairs_cc(pd.DataFrame(), n_test=5, cfg=cluster_cfg)
        assert len(set(labels)) == 5

    def test_output_length_matches_n_test(self, tiny_pair_df, cluster_cfg):
        labels = cluster_test_pairs_cc(tiny_pair_df, n_test=10, cfg=cluster_cfg)
        assert len(labels) == 10


class TestClusterTestPairsDispatcher:
    def test_dispatches_to_cc(self, cluster_cfg):
        cfg = dict(cluster_cfg)
        cfg["cluster_method"] = "cc"
        labels = cluster_test_pairs(pd.DataFrame(), n_test=4, cfg=cfg)
        assert len(labels) == 4

    def test_unknown_method_raises(self, cluster_cfg):
        cfg = dict(cluster_cfg)
        cfg["cluster_method"] = "bogus"
        with pytest.raises(ValueError, match="Unknown cluster_method"):
            cluster_test_pairs(pd.DataFrame(), n_test=4, cfg=cfg)


class TestAttachComponentsToKnown:
    def test_preserves_known_on_strong_match(self, cluster_cfg):
        # Component 0 has strong match to identity "known_id_a".
        comp_labels = np.array([0, 0, 1], dtype=np.int32)
        pair_tg = pd.DataFrame(
            {
                "i": [0, 1, 2],
                "j": [0, 0, 1],
                "p_same": [0.99, 0.98, 0.20],
            }
        )
        train_meta = pd.DataFrame({"identity": ["known_id_a", "known_id_b"]})
        attach = attach_components_to_known(
            comp_labels, pair_tg, train_meta, cluster_cfg
        )
        assert attach == {0: "known_id_a"}

    def test_no_attach_when_below_threshold(self, cluster_cfg):
        cfg = dict(cluster_cfg)
        cfg["known_attach_p"] = 0.99  # very strict
        comp_labels = np.array([0, 0, 1], dtype=np.int32)
        pair_tg = pd.DataFrame(
            {
                "i": [0, 1, 2],
                "j": [0, 0, 1],
                "p_same": [0.70, 0.60, 0.20],
            }
        )
        train_meta = pd.DataFrame({"identity": ["known_id_a", "known_id_b"]})
        attach = attach_components_to_known(comp_labels, pair_tg, train_meta, cfg)
        assert attach == {}

    def test_empty_pair_tg_returns_empty(self, cluster_cfg):
        train_meta = pd.DataFrame({"identity": ["a", "b"]})
        attach = attach_components_to_known(
            np.array([0], dtype=np.int32), pd.DataFrame(), train_meta, cluster_cfg
        )
        assert attach == {}


class TestWriteLabelsAndAttach:
    def test_round_trip(self, tmp_path):
        labels = np.array([0, 0, 1, 2], dtype=np.int32)
        attach = {0: "known_a", 2: "known_b"}
        labels_path = str(tmp_path / "sub" / "labels.npy")
        attach_path = str(tmp_path / "sub" / "comp_attach.json")

        write_labels_and_attach(labels_path, attach_path, labels, attach)

        assert os.path.exists(labels_path)
        assert os.path.exists(attach_path)
        np.testing.assert_array_equal(np.load(labels_path), labels)
        with open(attach_path) as f:
            recovered = json.load(f)
        # JSON keys are always strings after round-trip; helper coerces
        # int -> str during write, values remain str.
        assert recovered == {"0": "known_a", "2": "known_b"}

    def test_exact_filename_no_npy_suffix_appended(self, tmp_path):
        """np.save normally appends .npy to string paths; helper must not."""
        labels_path = str(tmp_path / "labels.npy")
        attach_path = str(tmp_path / "attach.json")
        write_labels_and_attach(
            labels_path, attach_path, np.array([0], dtype=np.int32), {}
        )
        # No spurious "labels.npy.npy" sidecar.
        children = sorted(p.name for p in tmp_path.iterdir())
        assert children == ["attach.json", "labels.npy"]
