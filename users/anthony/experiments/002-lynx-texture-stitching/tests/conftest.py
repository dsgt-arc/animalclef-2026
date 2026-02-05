"""Pytest configuration and shared fixtures."""

import os
import sys
from pathlib import Path

import pytest

# Canonical path constants -- single source of truth
REPO_ROOT = Path(__file__).parents[5]
FAUNA_ROOT = REPO_ROOT / "vendor" / "3DAnimals"
CHECKPOINT_PATH = (
    FAUNA_ROOT / "results" / "fauna" / "pretrained_fauna" / "pretrained_fauna.pth"
)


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
    return REPO_ROOT / "data" / "czechlynx"


@pytest.fixture(scope="session", autouse=True)
def _fauna_on_path():
    """Ensure Fauna vendor directory is on sys.path for all tests."""
    fauna_str = str(FAUNA_ROOT)
    if fauna_str not in sys.path:
        sys.path.insert(0, fauna_str)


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
