"""Tests for image selection."""

import pandas as pd
import pytest

from keypoint_viz.select import select_images


@pytest.fixture
def full_metadata():
    """Metadata with all columns present."""
    return pd.DataFrame(
        {
            "dataset": ["TestSpecies"] * 10,
            "split": ["train"] * 10,
            "image_id": [f"img_{i}" for i in range(10)],
            "path": [f"images/img_{i}.jpg" for i in range(10)],
            "identity": [f"id_{i % 4}" for i in range(10)],
            "orientation": [
                "left",
                "right",
                "left",
                "right",
                "left",
                "front",
                "back",
                "left",
                "right",
                "front",
            ],
        }
    )


def test_select_basic(full_metadata):
    """Basic selection returns requested number of images."""
    result = select_images(full_metadata, "TestSpecies", n_images=3)
    assert len(result) == 3
    assert "image_id" in result.columns
    assert "path" in result.columns


def test_select_no_orientation_column():
    """Selection works when orientation column is missing."""
    df = pd.DataFrame(
        {
            "dataset": ["TestSpecies"] * 10,
            "split": ["train"] * 10,
            "image_id": [f"img_{i}" for i in range(10)],
            "path": [f"path_{i}" for i in range(10)],
            "identity": [f"id_{i % 3}" for i in range(10)],
        }
    )
    result = select_images(df, "TestSpecies", n_images=3)
    assert len(result) == 3
    assert "orientation" not in result.columns


def test_select_no_identity_column():
    """Selection works when identity column is missing."""
    df = pd.DataFrame(
        {
            "dataset": ["TestSpecies"] * 10,
            "split": ["test"] * 10,
            "image_id": [f"img_{i}" for i in range(10)],
            "path": [f"path_{i}" for i in range(10)],
        }
    )
    result = select_images(df, "TestSpecies", n_images=3)
    assert len(result) == 3
    assert "identity" not in result.columns


def test_select_fewer_images_than_requested():
    """Returns all available when fewer than n_images exist."""
    df = pd.DataFrame(
        {
            "dataset": ["TestSpecies"] * 2,
            "split": ["train"] * 2,
            "image_id": ["a", "b"],
            "path": ["p_a", "p_b"],
            "identity": ["id_1", "id_2"],
            "orientation": ["left", "right"],
        }
    )
    result = select_images(df, "TestSpecies", n_images=10)
    assert len(result) == 2


def test_select_uses_test_split_when_no_train():
    """Falls back to test split (TexasHornedLizards pattern)."""
    df = pd.DataFrame(
        {
            "dataset": ["Discovery"] * 5,
            "split": ["test"] * 5,
            "image_id": [f"img_{i}" for i in range(5)],
            "path": [f"path_{i}" for i in range(5)],
        }
    )
    result = select_images(df, "Discovery", n_images=3)
    assert len(result) == 3


def test_select_empty_species():
    """Returns empty DataFrame for nonexistent species."""
    df = pd.DataFrame(
        {
            "dataset": ["Other"] * 5,
            "split": ["train"] * 5,
            "image_id": [f"img_{i}" for i in range(5)],
            "path": [f"path_{i}" for i in range(5)],
        }
    )
    result = select_images(df, "NonExistent", n_images=3)
    assert len(result) == 0


def test_select_deterministic(full_metadata):
    """Same seed produces same selection."""
    r1 = select_images(full_metadata, "TestSpecies", n_images=3, seed=42)
    r2 = select_images(full_metadata, "TestSpecies", n_images=3, seed=42)
    assert list(r1["image_id"]) == list(r2["image_id"])
