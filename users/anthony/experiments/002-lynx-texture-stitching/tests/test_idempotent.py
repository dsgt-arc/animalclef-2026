"""Tests for idempotent pipeline behavior."""

import numpy as np
import pytest

from lynx_stitching.cli import _infer_outputs_exist
from lynx_stitching.data.prepare import (
    save_fauna_input,
)


@pytest.fixture
def prepared_dir(tmp_path):
    """Create a fake prepared image directory with one individual."""
    individual_dir = tmp_path / "prepared" / "lynx_001"
    individual_dir.mkdir(parents=True)

    # Create two fake prepared images
    for i in range(2):
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        mask = np.ones((256, 256), dtype=np.uint8)
        save_fauna_input(img, mask, individual_dir, f"img_{i}")

    return tmp_path / "prepared"


class TestPrepareIdempotent:
    """Test that prepare_czechlynx skips existing outputs."""

    def test_save_fauna_input_creates_files(self, tmp_path):
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        mask = np.ones((256, 256), dtype=np.uint8)
        rgb_path, mask_path = save_fauna_input(img, mask, tmp_path, "test")

        assert rgb_path.exists()
        assert mask_path.exists()

    def test_save_fauna_input_idempotent(self, tmp_path):
        """Saving the same image twice overwrites cleanly."""
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        mask = np.ones((256, 256), dtype=np.uint8)
        save_fauna_input(img, mask, tmp_path, "test")
        save_fauna_input(img, mask, tmp_path, "test")

        assert (tmp_path / "test_rgb.png").exists()
        assert (tmp_path / "test_mask.png").exists()


class TestInferOutputsExist:
    """Test the output existence check for inference."""

    def test_returns_false_when_no_outputs(self, tmp_path):
        assert not _infer_outputs_exist(tmp_path, "img_0")

    def test_returns_false_when_partial_outputs(self, tmp_path):
        (tmp_path / "img_0_mesh.obj").touch()
        (tmp_path / "img_0_pose.txt").touch()
        # Missing render, uv, vis
        assert not _infer_outputs_exist(tmp_path, "img_0")

    def test_returns_true_when_all_outputs_exist(self, tmp_path):
        for suffix in ("_mesh.obj", "_pose.txt", "_render.png", "_uv.png", "_vis.png"):
            (tmp_path / f"img_0{suffix}").touch()
        assert _infer_outputs_exist(tmp_path, "img_0")

    def test_different_names_independent(self, tmp_path):
        for suffix in ("_mesh.obj", "_pose.txt", "_render.png", "_uv.png", "_vis.png"):
            (tmp_path / f"img_0{suffix}").touch()
        assert _infer_outputs_exist(tmp_path, "img_0")
        assert not _infer_outputs_exist(tmp_path, "img_1")
