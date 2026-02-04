"""Pytest configuration and shared fixtures."""

import os
from pathlib import Path

import pytest


def get_czechlynx_root() -> Path:
    """Get the CzechLynx dataset root directory.

    Uses CZECHLYNX_ROOT environment variable if set,
    otherwise uses the scratch data directory.
    """
    if env_root := os.environ.get("CZECHLYNX_ROOT"):
        return Path(env_root)

    # Default to scratch data directory
    scratch_root = Path.home() / "scratch" / "animalclef-2026" / "data" / "czechlynx"
    if scratch_root.exists():
        return scratch_root

    # Fallback to repo-level data directory
    repo_root = Path(__file__).parents[
        4
    ]  # tests -> 002-lynx -> experiments -> anthony -> users
    repo_root = repo_root.parent.parent  # -> animalclef-2026
    return repo_root / "data" / "czechlynx"


@pytest.fixture(scope="session")
def czechlynx_root():
    """Get CzechLynx dataset root.

    Returns the path to the CzechLynx dataset if it exists.
    Skips tests if the dataset is not available.
    """
    root = get_czechlynx_root()

    # Check if data exists
    if not root.exists() or not (root / "metadata.csv").exists():
        pytest.skip(
            f"CzechLynx dataset not found at {root}. "
            "Download via Kaggle: wildlife_datasets.datasets.CzechLynx.download()"
        )

    return root
