"""Tests for merge.py — weighted averaging, coverage, error handling."""

from pathlib import Path

import numpy as np
import pytest

from gaussian_fusion.extract import VertexColorResult, save_vertex_colors
from gaussian_fusion.merge import merge_vertex_colors


def _make_npz(tmpdir: Path, name: str, colors: np.ndarray, weights: np.ndarray) -> Path:
    """Helper to create a .npz file for testing."""
    V = colors.shape[0]
    result = VertexColorResult(
        colors=colors.astype(np.float32),
        weights=weights.astype(np.float32),
        positions=np.zeros((V, 3), dtype=np.float32),
    )
    path = tmpdir / f"{name}.npz"
    save_vertex_colors(result, path)
    return path


class TestMerge:
    def test_single_view_identity(self, tmp_path):
        """Merging one view returns normalized colors."""
        V = 10
        # In extract, colors are already weight*color, weights are accumulated
        # So if weight=1.0 and colors=[w*c], then merged = colors/weights = c
        raw_colors = np.array([[1.0, 0.0, 0.0]] * V, dtype=np.float32)  # red, linear
        weights = np.ones(V, dtype=np.float32)
        weighted_colors = raw_colors * weights[:, None]

        path = _make_npz(tmp_path, "view0", weighted_colors, weights)
        merged = merge_vertex_colors([path])

        # After merge: should get sRGB version of the linear red
        assert merged.colors.shape == (V, 3)
        assert merged.coverage == pytest.approx(1.0)
        assert merged.num_views == 1
        # Red channel should be close to linear_to_srgb(1.0) = 1.0
        assert merged.colors[0, 0] == pytest.approx(1.0, abs=0.01)

    def test_two_views_weighted_average(self, tmp_path):
        """Correct weighted blend of two views."""
        V = 5
        # View 1: red with weight 2.0
        colors1 = np.array([[2.0, 0.0, 0.0]] * V, dtype=np.float32)  # weight*color
        weights1 = np.full(V, 2.0, dtype=np.float32)
        # View 2: blue with weight 1.0
        colors2 = np.array([[0.0, 0.0, 1.0]] * V, dtype=np.float32)
        weights2 = np.ones(V, dtype=np.float32)

        p1 = _make_npz(tmp_path, "v1", colors1, weights1)
        p2 = _make_npz(tmp_path, "v2", colors2, weights2)

        merged = merge_vertex_colors([p1, p2])

        # Linear average: (2*red + 1*blue) / 3 = (2/3, 0, 1/3)
        expected_r_linear = 2.0 / 3.0
        expected_b_linear = 1.0 / 3.0

        import torch
        from gaussian_fusion.extract import linear_to_srgb

        expected_r_srgb = linear_to_srgb(torch.tensor(expected_r_linear)).item()
        expected_b_srgb = linear_to_srgb(torch.tensor(expected_b_linear)).item()

        assert merged.colors[0, 0] == pytest.approx(expected_r_srgb, abs=0.02)
        assert merged.colors[0, 2] == pytest.approx(expected_b_srgb, abs=0.02)
        assert merged.num_views == 2

    def test_coverage_with_partial_visibility(self, tmp_path):
        """Coverage fraction matches partially visible vertices."""
        V = 100
        colors = np.zeros((V, 3), dtype=np.float32)
        weights = np.zeros(V, dtype=np.float32)
        # Only 60 out of 100 vertices have observations
        weights[:60] = 1.0
        colors[:60] = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)

        path = _make_npz(tmp_path, "partial", colors, weights)
        merged = merge_vertex_colors([path])

        assert merged.coverage == pytest.approx(0.6, abs=0.01)

    def test_vertex_count_mismatch_raises(self, tmp_path):
        """Mismatched vertex counts raise ValueError."""
        colors1 = np.zeros((100, 3), dtype=np.float32)
        weights1 = np.ones(100, dtype=np.float32)
        colors2 = np.zeros((50, 3), dtype=np.float32)
        weights2 = np.ones(50, dtype=np.float32)

        p1 = _make_npz(tmp_path, "a", colors1, weights1)
        p2 = _make_npz(tmp_path, "b", colors2, weights2)

        with pytest.raises(ValueError, match="Vertex count mismatch"):
            merge_vertex_colors([p1, p2])

    def test_empty_paths_raises(self):
        """Empty path list raises ValueError."""
        with pytest.raises(ValueError, match="No .npz paths"):
            merge_vertex_colors([])
