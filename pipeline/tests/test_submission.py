"""Tests for submission helpers (label format, ARI)."""

from __future__ import annotations


import numpy as np
import pandas as pd

from animalclef.tasks.submission import (
    compute_ari,
    make_submission_labels,
    write_submission,
)


class TestMakeSubmissionLabels:
    def test_cluster_label_format(self):
        test_meta = pd.DataFrame({"image_id": ["a", "b", "c"]})
        comp_labels = np.array([0, 0, 1], dtype=np.int32)
        train_meta = pd.DataFrame()  # no known identities
        out = make_submission_labels(
            species="LynxID2025",
            test_meta=test_meta,
            comp_labels=comp_labels,
            train_meta=train_meta,
            comp_attach={},
        )
        assert list(out.columns) == ["image_id", "cluster"]
        assert len(out) == 3
        for label in out["cluster"]:
            assert label.startswith("cluster_LynxID2025_")

    def test_attached_components_use_known_cid(self):
        test_meta = pd.DataFrame({"image_id": ["a", "b", "c", "d"]})
        comp_labels = np.array([0, 0, 1, 2], dtype=np.int32)
        train_meta = pd.DataFrame({"identity": ["id_z", "id_a"]})
        attach = {0: "id_a"}  # comp 0 -> known identity "id_a"
        out = make_submission_labels(
            species="SeaTurtleID2022",
            test_meta=test_meta,
            comp_labels=comp_labels,
            train_meta=train_meta,
            comp_attach=attach,
        )
        # Known identities are sorted: ["id_a", "id_z"] => id_a=0, id_z=1.
        # comp 1 and comp 2 are novel => cids 2 and 3.
        assert out.loc[0, "cluster"] == "cluster_SeaTurtleID2022_0"
        assert out.loc[1, "cluster"] == "cluster_SeaTurtleID2022_0"
        assert out.loc[2, "cluster"].startswith("cluster_SeaTurtleID2022_")
        assert out.loc[3, "cluster"].startswith("cluster_SeaTurtleID2022_")
        # Novel components get ids >= len(known_ids) = 2.
        novel_cids = {int(out.loc[i, "cluster"].split("_")[-1]) for i in (2, 3)}
        assert all(cid >= 2 for cid in novel_cids)


class TestComputeARI:
    def test_perfect_match_is_one(self):
        labels = ["a", "a", "b", "b", "c"]
        assert compute_ari(labels, labels) == 1.0

    def test_random_is_near_zero(self):
        rng = np.random.default_rng(0)
        true_labels = np.repeat(np.arange(20), 5).tolist()  # 20 identities, 100 pts
        random_labels = rng.integers(0, 20, size=len(true_labels)).tolist()
        ari = compute_ari(true_labels, random_labels)
        assert abs(ari) < 0.1

    def test_handles_string_labels(self):
        true_labels = ["cluster_A_0", "cluster_A_0", "cluster_A_1"]
        pred_labels = ["cluster_B_3", "cluster_B_3", "cluster_B_7"]
        # Same partition structure -> ARI = 1.0
        assert compute_ari(true_labels, pred_labels) == 1.0


def test_write_submission_creates_dir(tmp_path):
    preds = pd.DataFrame({"image_id": ["a", "b"], "cluster": ["c1", "c2"]})
    out_path = tmp_path / "nested" / "dir" / "sub.csv"
    write_submission(str(out_path), preds)
    assert out_path.exists()
    round_trip = pd.read_csv(out_path)
    assert list(round_trip.columns) == ["image_id", "cluster"]
    assert len(round_trip) == 2


def test_write_submission_fills_from_sample(tmp_path):
    sample_path = tmp_path / "sample.csv"
    pd.DataFrame({"image_id": ["a", "b", "c"], "cluster": ["?", "?", "?"]}).to_csv(
        sample_path, index=False
    )
    preds = pd.DataFrame({"image_id": ["a", "b"], "cluster": ["c1", "c2"]})
    out_path = tmp_path / "out.csv"
    write_submission(str(out_path), preds, sample_submission_path=str(sample_path))
    round_trip = pd.read_csv(out_path)
    assert (
        round_trip.loc[round_trip["image_id"] == "c", "cluster"].iloc[0]
        == "cluster_error_0"
    )
