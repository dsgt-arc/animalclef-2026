"""Preflight checks for Gaussian texture fusion pipeline.

These tests FAIL (not skip) when prerequisites are missing.
Run before expensive pipeline stages to catch setup issues early:

    pytest tests/test_preflight.py -v --tb=short
"""

import importlib.util
import os
from pathlib import Path

# Inline path constants (conftest.py is not importable as a regular module)
# test_preflight.py -> tests -> 003-... -> experiments -> anthony -> users -> animalclef-2026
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
    """Assert Fauna prerequisites exist."""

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
            "nvdiffrast not installed. "
            "Run: pip install git+https://github.com/NVlabs/nvdiffrast"
        )


class TestPreflightData:
    """Assert dataset prerequisites exist."""

    def test_czechlynx_root_exists(self):
        root = _get_czechlynx_root()
        assert root.exists(), (
            f"CzechLynx dataset not found at {root}. "
            "Run: sbatch jobs/download_czechlynx.sbatch"
        )

    def test_czechlynx_has_originals(self):
        root = _get_czechlynx_root()
        czechlynx_dir = root / "CzechLynx"
        assert czechlynx_dir.exists(), (
            f"CzechLynx originals directory not found at {czechlynx_dir}"
        )


class TestPreflightTopology:
    """Verify DMTet produces consistent topology across images (is_training=False)."""

    def test_prior_shape_topology_consistent(self):
        """Run Fauna on 2 images, assert prior_shape.v_pos.shape matches."""

        from gaussian_fusion.fauna import FaunaInference

        # Need at least 2 prepared images
        prepared_root = Path(__file__).parent.parent / "artifacts" / "prepared"
        if not prepared_root.exists():
            # Try 002's prepared dir
            prepared_root = (
                Path(__file__).parents[2]
                / "002-lynx-texture-stitching"
                / "artifacts"
                / "prepared"
            )

        assert prepared_root.exists(), (
            f"No prepared images at {prepared_root}. Run gf-extract first."
        )

        rgb_files = sorted(prepared_root.glob("*/*_rgb.png"))[:2]
        assert len(rgb_files) >= 2, "Need at least 2 prepared images for topology test"

        fauna = FaunaInference(CHECKPOINT_PATH)
        shapes = []
        for rgb in rgb_files:
            img = fauna.load_image(rgb)
            out = fauna.infer(img)
            shapes.append(out["prior_shape"].v_pos.shape)

        assert shapes[0] == shapes[1], (
            f"Prior shape topology mismatch: {shapes[0]} vs {shapes[1]}. "
            "DMTet should be deterministic with is_training=False."
        )
