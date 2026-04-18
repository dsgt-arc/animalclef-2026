"""Tests for animalclef.data (pure logic, no GPU / dataset download)."""

from __future__ import annotations

import pandas as pd
import pytest
from PIL import Image

from animalclef.data import (
    SquarePad,
    get_species_meta,
    get_train_test_split,
    split_by_species,
)


class TestSquarePad:
    def test_wider_than_tall(self):
        img = Image.new("RGB", (100, 60), color="red")
        out = SquarePad()(img)
        assert out.size == (100, 100)

    def test_taller_than_wide(self):
        img = Image.new("RGB", (40, 120), color="blue")
        out = SquarePad()(img)
        assert out.size == (120, 120)

    def test_already_square_is_noop(self):
        img = Image.new("RGB", (50, 50), color="green")
        out = SquarePad()(img)
        assert out.size == (50, 50)


@pytest.fixture
def tiny_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": [f"img_{i}" for i in range(8)],
            "identity": ["A", "A", "B", None, "X", "Y", None, None],
            "dataset": [
                "LynxID2025",
                "LynxID2025",
                "LynxID2025",
                "LynxID2025",
                "SeaTurtleID2022",
                "SeaTurtleID2022",
                "TexasHornedLizards",
                "TexasHornedLizards",
            ],
            "split": [
                "train",
                "train",
                "test",
                "train",  # identity is None -> should be dropped from train
                "train",
                "test",
                "test",
                "test",
            ],
            "path": [f"path/{i}.jpg" for i in range(8)],
        }
    )


class TestSplitBySpecies:
    def test_coverage(self, tiny_metadata):
        parts = split_by_species(tiny_metadata)
        total = sum(len(df) for df in parts.values())
        assert total == len(tiny_metadata)

    def test_keys_are_datasets(self, tiny_metadata):
        parts = split_by_species(tiny_metadata)
        assert set(parts.keys()) == {
            "LynxID2025",
            "SeaTurtleID2022",
            "TexasHornedLizards",
        }


class TestGetSpeciesMeta:
    def test_train_drops_missing_identity(self, tiny_metadata):
        lynx_train = get_species_meta(tiny_metadata, "LynxID2025", "train")
        # 3 train rows total; 1 has identity=None → dropped.
        assert len(lynx_train) == 2
        assert lynx_train["identity"].isna().sum() == 0

    def test_test_keeps_all(self, tiny_metadata):
        lizards = get_species_meta(tiny_metadata, "TexasHornedLizards", "test")
        assert len(lizards) == 2  # identity is NaN but keep for discovery

    def test_feat_row_is_zero_indexed(self, tiny_metadata):
        lynx_train = get_species_meta(tiny_metadata, "LynxID2025", "train")
        assert list(lynx_train["feat_row"]) == list(range(len(lynx_train)))

    def test_orig_index_preserved(self, tiny_metadata):
        # Salamanders don't exist -> empty.
        sal = get_species_meta(tiny_metadata, "SalamanderID2025", "train")
        assert len(sal) == 0
        # For lynx, orig_index should map back into the full metadata frame.
        lynx_test = get_species_meta(tiny_metadata, "LynxID2025", "test")
        for orig in lynx_test["orig_index"]:
            assert tiny_metadata.iloc[orig]["dataset"] == "LynxID2025"
            assert tiny_metadata.iloc[orig]["split"] == "test"


class TestGetTrainTestSplit:
    def test_lizards_have_no_train(self, tiny_metadata):
        train, test = get_train_test_split(tiny_metadata, "TexasHornedLizards")
        assert len(train) == 0
        assert len(test) == 2

    def test_no_image_overlap(self, tiny_metadata):
        train, test = get_train_test_split(tiny_metadata, "LynxID2025")
        assert set(train["image_id"]).isdisjoint(set(test["image_id"]))
