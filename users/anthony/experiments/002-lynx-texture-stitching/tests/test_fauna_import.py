"""Tests for Fauna model loading and imports."""

import sys
from pathlib import Path

import pytest


# Add vendor path for Fauna imports
# Path: tests/test_fauna_import.py -> 002-lynx-texture-stitching -> experiments -> anthony -> users -> animalclef-2026
FAUNA_ROOT = Path(__file__).parents[5] / "vendor" / "3DAnimals"


@pytest.fixture
def fauna_path():
    """Ensure Fauna is on Python path."""
    if str(FAUNA_ROOT) not in sys.path:
        sys.path.insert(0, str(FAUNA_ROOT))
    return FAUNA_ROOT


def _check_nvdiffrast():
    """Check if nvdiffrast is available."""
    try:
        import importlib.util

        return importlib.util.find_spec("nvdiffrast") is not None
    except ImportError:
        return False


class TestFaunaImports:
    """Tests for Fauna module imports."""

    def test_fauna_root_exists(self, fauna_path):
        """Fauna vendor directory must exist."""
        assert fauna_path.exists(), f"Fauna not found at {fauna_path}"

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_model_module(self, fauna_path):
        """Fauna model module should import."""
        from model import build_model

        assert build_model is not None

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_render_module(self, fauna_path):
        """Fauna render module should import."""
        from model.render import render

        assert hasattr(render, "render_uv")

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_mesh_module(self, fauna_path):
        """Fauna mesh utilities should import."""
        from model.render.mesh import make_mesh

        assert make_mesh is not None

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_skinning_module(self, fauna_path):
        """Fauna skinning module should import."""
        from model.geometry.skinning import estimate_bones, skinning

        assert estimate_bones is not None
        assert skinning is not None


@pytest.mark.skipif(
    not pytest.importorskip("torch").cuda.is_available() or not _check_nvdiffrast(),
    reason="CUDA not available or nvdiffrast not installed",
)
class TestFaunaModel:
    """Tests for Fauna model loading (requires CUDA)."""

    @pytest.fixture
    def checkpoint_path(self):
        """Get Fauna checkpoint path."""
        checkpoint = FAUNA_ROOT / "checkpoints" / "fauna.pth"
        if not checkpoint.exists():
            pytest.skip(f"Fauna checkpoint not found at {checkpoint}")
        return checkpoint

    def test_fauna_inference_wrapper_init(self, fauna_path):
        """FaunaInference wrapper should initialize."""
        from lynx_stitching.inference import FaunaInference

        # Just test initialization, not model loading
        fauna = FaunaInference(
            checkpoint_path=FAUNA_ROOT / "checkpoints" / "fauna.pth",
            device="cuda",
        )
        assert fauna is not None
        assert fauna._model is None  # Should be lazy loaded

    def test_fauna_model_loads(self, fauna_path, checkpoint_path):
        """Fauna model should load from checkpoint."""
        import torch
        from omegaconf import OmegaConf
        from model import build_model
        from model.utils.misc import setup_runtime

        # Load config
        config_path = FAUNA_ROOT / "config" / "test_fauna.yaml"
        if not config_path.exists():
            pytest.skip("Fauna config not found")

        cfg = OmegaConf.load(config_path)
        device = setup_runtime(cfg)

        # Build model
        model = build_model(cfg.model)

        # Load checkpoint
        cp = torch.load(checkpoint_path, map_location=device)
        model.load_model_state(cp)
        model.to(device)

        assert model is not None

    def test_render_uv_function(self, fauna_path):
        """render_uv function should be accessible."""
        from model.render.render import render_uv

        assert render_uv is not None
        assert callable(render_uv)
