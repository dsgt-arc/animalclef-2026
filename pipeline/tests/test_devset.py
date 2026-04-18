from __future__ import annotations

import pandas as pd

from animalclef.devset import (
    allocate_group_quota,
    build_dev_metadata,
    build_labeled_species_dev_split,
    build_lizard_dev_split,
    identity_size_bucket,
    stratified_identity_sample,
)


def _make_rows(dataset: str, identity: str | None, split: str, n: int, start: int):
    rows = []
    for i in range(n):
        image_id = f"{dataset}_{start + i:04d}"
        rows.append(
            {
                "image_id": image_id,
                "identity": identity,
                "path": f"images/{dataset}/{image_id}.jpg",
                "date": f"2026-01-{(i % 9) + 1:02d}",
                "orientation": "L",
                "species": dataset,
                "split": split,
                "dataset": dataset,
            }
        )
    return rows


def synthetic_metadata() -> pd.DataFrame:
    rows = []
    start = 0
    for dataset, counts in {
        "LynxID2025": {
            "lynx_a": 5,
            "lynx_b": 4,
            "lynx_c": 2,
            "lynx_d": 1,
            "lynx_e": 3,
            "lynx_f": 2,
            "lynx_g": 4,
            "lynx_h": 5,
        },
        "SalamanderID2025": {
            "sal_a": 1,
            "sal_b": 1,
            "sal_c": 2,
            "sal_d": 3,
            "sal_e": 2,
            "sal_f": 1,
            "sal_g": 4,
            "sal_h": 2,
            "sal_i": 3,
            "sal_j": 1,
        },
        "SeaTurtleID2022": {
            "sea_a": 6,
            "sea_b": 5,
            "sea_c": 3,
            "sea_d": 4,
            "sea_e": 2,
            "sea_f": 7,
            "sea_g": 3,
            "sea_h": 5,
            "sea_i": 2,
            "sea_j": 4,
        },
    }.items():
        for ident, n in counts.items():
            rows.extend(_make_rows(dataset, ident, "train", n, start))
            start += n
    rows.extend(_make_rows("TexasHornedLizards", None, "test", 80, start))
    return pd.DataFrame(rows)


class TestDevsetHelpers:
    def test_identity_size_bucket(self):
        assert identity_size_bucket(1) == "1"
        assert identity_size_bucket(2) == "2"
        assert identity_size_bucket(4) == "3-5"
        assert identity_size_bucket(9) == "6-10"
        assert identity_size_bucket(12) == "11-20"
        assert identity_size_bucket(30) == "21+"

    def test_allocate_group_quota_preserves_total(self):
        quotas = allocate_group_quota({"a": 10, "b": 5, "c": 1}, total=4)
        assert sum(quotas.values()) == 4
        assert quotas["a"] >= quotas["c"]

    def test_stratified_identity_sample_is_deterministic(self):
        counts = pd.Series({"a": 1, "b": 2, "c": 5, "d": 9, "e": 12})
        first = stratified_identity_sample(counts, total=3, seed=42)
        second = stratified_identity_sample(counts, total=3, seed=42)
        assert first == second
        assert len(first) == 3


class TestBuildLabeledSpeciesDevSplit:
    def test_builds_known_and_unknown_test_rows(self):
        metadata = synthetic_metadata()
        rows, truth, summary = build_labeled_species_dev_split(
            metadata,
            "LynxID2025",
            fraction=0.5,
            seed=42,
            min_identities=4,
        )
        train = rows[rows["split"] == "train"]
        test = rows[rows["split"] == "test"]
        assert len(train) > 0
        assert len(test) > 0
        assert test["identity"].isna().all()
        assert truth["true_identity"].notna().all()
        assert summary["known_identities"] >= 1
        assert summary["unknown_identities"] >= 1


class TestBuildDevMetadata:
    def test_full_dev_metadata_keeps_all_species(self):
        metadata = synthetic_metadata()
        dev_meta, truth, summary = build_dev_metadata(
            metadata,
            fraction=0.4,
            seed=42,
            texas_fraction=0.25,
        )
        assert set(dev_meta["dataset"].unique()) == {
            "LynxID2025",
            "SalamanderID2025",
            "SeaTurtleID2022",
            "TexasHornedLizards",
        }
        assert set(truth["dataset"].unique()) == {
            "LynxID2025",
            "SalamanderID2025",
            "SeaTurtleID2022",
        }
        assert summary["totals"]["truth_rows"] == len(truth)

    def test_texas_fallback_samples_images(self):
        metadata = synthetic_metadata()
        texas_rows, summary = build_lizard_dev_split(metadata, fraction=0.2, seed=7)
        assert len(texas_rows) == summary["dev_test_images"]
        assert texas_rows["identity"].isna().all()
        assert (texas_rows["split"] == "test").all()

    def test_species_fraction_override_changes_workload_mix(self):
        metadata = synthetic_metadata()
        extra = []
        start = 10000
        for idx in range(8):
            extra.extend(
                _make_rows("SeaTurtleID2022", f"sea_extra_{idx}", "train", 3, start)
            )
            start += 3
        for idx in range(8):
            extra.extend(
                _make_rows("LynxID2025", f"lynx_extra_{idx}", "train", 3, start)
            )
            start += 3
        metadata = pd.concat([metadata, pd.DataFrame(extra)], ignore_index=True)

        base_meta, _, _ = build_dev_metadata(
            metadata,
            fraction=1.0,
            seed=42,
            texas_fraction=0.25,
        )
        tuned_meta, _, _ = build_dev_metadata(
            metadata,
            fraction=1.0,
            species_fractions={"SeaTurtleID2022": 0.2, "LynxID2025": 0.6},
            seed=42,
            texas_fraction=0.25,
        )
        base_counts = base_meta[base_meta["split"] == "test"].groupby("dataset").size()
        tuned_counts = (
            tuned_meta[tuned_meta["split"] == "test"].groupby("dataset").size()
        )
        assert tuned_counts["SeaTurtleID2022"] < base_counts["SeaTurtleID2022"]
        assert tuned_counts["LynxID2025"] != base_counts["LynxID2025"]
