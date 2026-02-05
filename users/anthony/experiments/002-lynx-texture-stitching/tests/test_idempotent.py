"""Tests for idempotent pipeline behavior."""

import numpy as np

from lynx_stitching.cli import INFER_SENTINEL, _infer_outputs_exist
from lynx_stitching.data.prepare import save_fauna_input


class TestPrepareIdempotent:
    """Test that save_fauna_input creates files correctly."""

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
    """Test sentinel-based skip logic for inference."""

    def test_returns_false_when_no_sentinel(self, tmp_path):
        assert not _infer_outputs_exist(tmp_path, "img_0")

    def test_returns_false_when_partial_outputs_no_sentinel(self, tmp_path):
        """Partial outputs without sentinel should NOT be skipped."""
        (tmp_path / "img_0_mesh.obj").touch()
        (tmp_path / "img_0_pose.txt").touch()
        (tmp_path / "img_0_render.png").touch()
        assert not _infer_outputs_exist(tmp_path, "img_0")

    def test_returns_true_when_sentinel_exists(self, tmp_path):
        (tmp_path / f"img_0{INFER_SENTINEL}").touch()
        assert _infer_outputs_exist(tmp_path, "img_0")

    def test_different_names_independent(self, tmp_path):
        (tmp_path / f"img_0{INFER_SENTINEL}").touch()
        assert _infer_outputs_exist(tmp_path, "img_0")
        assert not _infer_outputs_exist(tmp_path, "img_1")

    def test_force_ignores_sentinel(self, tmp_path):
        """The sentinel check itself always returns True; --force bypasses the caller."""
        (tmp_path / f"img_0{INFER_SENTINEL}").touch()
        # _infer_outputs_exist returns True, but the caller skips when force=True
        assert _infer_outputs_exist(tmp_path, "img_0")
