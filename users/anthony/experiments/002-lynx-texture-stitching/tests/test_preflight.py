"""Preflight checks for pipeline jobs.

These tests FAIL (not skip) when prerequisites are missing.
Run before expensive pipeline stages to catch setup issues early:

    pytest tests/test_preflight.py -v --tb=short
"""

import importlib.util
import os
from pathlib import Path

# Inline path constants (conftest.py is not importable as a regular module)
REPO_ROOT = Path(__file__).parents[5]
FAUNA_ROOT = REPO_ROOT / "vendor" / "3DAnimals"
CHECKPOINT_PATH = (
    FAUNA_ROOT / "results" / "fauna" / "pretrained_fauna" / "pretrained_fauna.pth"
)


def _get_czechlynx_root() -> Path:
    if env_root := os.environ.get("CZECHLYNX_ROOT"):
        return Path(env_root)
    scratch_root = Path.home() / "scratch" / "animalclef-2026" / "data" / "czechlynx"
    if scratch_root.exists():
        return scratch_root
    return REPO_ROOT / "data" / "czechlynx"


class TestPreflightFauna:
    """Assert Fauna prerequisites exist. Failures mean setup_fauna.sbatch needs to run."""

    def test_fauna_root_exists(self):
        assert FAUNA_ROOT.exists(), (
            f"Fauna vendor dir not found at {FAUNA_ROOT}. "
            "Run: git submodule update --init vendor/3DAnimals"
        )

    def test_checkpoint_exists(self):
        assert CHECKPOINT_PATH.exists(), (
            f"Fauna checkpoint not found at {CHECKPOINT_PATH}. "
            "Run: sbatch jobs/setup_fauna.sbatch"
        )

    def test_cuda_available(self):
        import torch

        assert torch.cuda.is_available(), "CUDA not available on this node"

    def test_nvdiffrast_installed(self):
        assert importlib.util.find_spec("nvdiffrast") is not None, (
            "nvdiffrast not installed. Run: sbatch jobs/setup_fauna.sbatch"
        )

    def test_pytorch3d_installed(self):
        assert importlib.util.find_spec("pytorch3d") is not None, (
            "pytorch3d not installed. Fauna's AnimalModel requires it."
        )


class TestPreflightData:
    """Assert dataset prerequisites exist."""

    def test_czechlynx_root_exists(self):
        root = _get_czechlynx_root()
        assert root.exists(), (
            f"CzechLynx dataset not found at {root}. "
            "Run: sbatch jobs/download_czechlynx.sbatch"
        )

    def test_czechlynx_metadata_exists(self):
        root = _get_czechlynx_root()
        metadata = root / "metadata.csv"
        assert metadata.exists(), (
            f"metadata.csv not found at {metadata}. "
            "Create symlink: ln -s CzechLynxDataset-Metadata-Real.csv metadata.csv"
        )
