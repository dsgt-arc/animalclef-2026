"""Tests for fuse.py — Gaussian-weighted surfel fusion."""

from pathlib import Path

import numpy as np
import pytest

from gaussian_fusion.extract import SurfelCloud, save_surfels
from gaussian_fusion.fuse import FuseResult, fuse_surfels, load_fused, save_fused


def _make_surfel_npz(
    tmpdir: Path,
    name: str,
    positions: np.ndarray,
    colors: np.ndarray,
    weights: np.ndarray,
) -> Path:
    """Helper to save a SurfelCloud .npz for testing."""
    cloud = SurfelCloud(
        canonical_pos=positions.astype(np.float32),
        canonical_normal=np.zeros_like(positions, dtype=np.float32),
        color=colors.astype(np.float32),
        weight=weights.astype(np.float32),
        image_id=name,
        num_raw_pixels=len(positions),
    )
    path = tmpdir / f"{name}.npz"
    save_surfels(cloud, path)
    return path


class TestFuseSurfels:
    def test_single_cloud_identity(self, tmp_path):
        """Single surfel cloud placed exactly at vertices → identity colors."""
        V = 10
        # Place surfels exactly at vertex positions
        positions = np.random.rand(V, 3).astype(np.float32)
        # Linear red
        colors = np.tile([1.0, 0.0, 0.0], (V, 1)).astype(np.float32)
        weights = np.ones(V, dtype=np.float32)

        path = _make_surfel_npz(tmp_path, "view0", positions, colors, weights)

        result = fuse_surfels(
            [path],
            canonical_v_pos=positions,
            sigma=0.01,
            k_neighbors=1,
        )

        assert result.colors.shape == (V, 3)
        assert result.num_views == 1
        # Red channel should be sRGB(1.0) = 1.0
        np.testing.assert_allclose(result.colors[:, 0], 1.0, atol=0.01)
        # Green/blue should be ~0
        assert result.colors[:, 1].max() < 0.05
        assert result.colors[:, 2].max() < 0.05

    def test_two_clouds_blending(self, tmp_path):
        """Two surfel clouds at same positions blend correctly."""
        V = 5
        positions = np.zeros((V, 3), dtype=np.float32)
        positions[:, 0] = np.arange(V) * 0.01  # spread along x

        # Cloud 1: red, weight 1
        colors1 = np.tile([0.5, 0.0, 0.0], (V, 1)).astype(np.float32)
        weights1 = np.ones(V, dtype=np.float32)

        # Cloud 2: blue, weight 1
        colors2 = np.tile([0.0, 0.0, 0.5], (V, 1)).astype(np.float32)
        weights2 = np.ones(V, dtype=np.float32)

        p1 = _make_surfel_npz(tmp_path, "v1", positions, colors1, weights1)
        p2 = _make_surfel_npz(tmp_path, "v2", positions, colors2, weights2)

        result = fuse_surfels(
            [p1, p2],
            canonical_v_pos=positions,
            sigma=0.01,
            k_neighbors=4,
        )

        assert result.num_views == 2
        # With equal weights and positions, should get average in linear:
        # (0.5 + 0.0) / 2 = 0.25 red, (0.0 + 0.5) / 2 = 0.25 blue
        # sRGB(0.25) ≈ 0.537
        assert 0.4 < result.colors[0, 0] < 0.7  # red channel
        assert 0.4 < result.colors[0, 2] < 0.7  # blue channel

    def test_coverage_fraction(self, tmp_path):
        """Vertices far from any surfel have zero coverage."""
        # Surfels only near origin
        surfel_pos = np.zeros((20, 3), dtype=np.float32)
        surfel_pos[:, 0] = np.linspace(0, 0.01, 20)
        colors = np.full((20, 3), 0.5, dtype=np.float32)
        weights = np.ones(20, dtype=np.float32)

        path = _make_surfel_npz(tmp_path, "near", surfel_pos, colors, weights)

        # Vertices: half near origin, half far away
        V = 20
        canon_v = np.zeros((V, 3), dtype=np.float32)
        canon_v[:10, 0] = np.linspace(0, 0.01, 10)  # near surfels
        canon_v[10:, 0] = np.linspace(10.0, 11.0, 10)  # far away

        result = fuse_surfels(
            [path],
            canonical_v_pos=canon_v,
            sigma=0.005,
            k_neighbors=8,
        )

        # Far vertices should have ~0 confidence (Gaussian decays)
        assert result.confidence[10:].max() < 1e-6
        assert result.coverage < 1.0
        assert result.coverage >= 0.4  # at least half should be covered

    def test_empty_paths_raises(self):
        """Empty path list raises ValueError."""
        with pytest.raises(ValueError, match="No surfel paths"):
            fuse_surfels([], canonical_v_pos=np.zeros((10, 3)))

    def test_format_compatible_with_render(self, tmp_path):
        """Output npz has same keys as old merge format."""
        V = 10
        positions = np.random.rand(V, 3).astype(np.float32)
        colors = np.full((V, 3), 0.5, dtype=np.float32)
        weights = np.ones(V, dtype=np.float32)

        path = _make_surfel_npz(tmp_path, "view0", positions, colors, weights)

        result = fuse_surfels(
            [path],
            canonical_v_pos=positions,
            sigma=0.01,
            k_neighbors=1,
        )

        out_path = tmp_path / "merged.npz"
        save_fused(result, out_path)

        # Verify npz keys match what render.py expects
        data = np.load(out_path)
        assert "positions" in data
        assert "colors" in data
        assert "confidence" in data
        assert "coverage" in data
        assert "num_views" in data


class TestFuseIO:
    def test_save_load_roundtrip(self, tmp_path):
        """FuseResult serialization roundtrip."""
        V = 50
        result = FuseResult(
            positions=np.random.rand(V, 3).astype(np.float32),
            colors=np.random.rand(V, 3).astype(np.float32),
            confidence=np.random.rand(V).astype(np.float32),
            coverage=0.85,
            num_views=10,
        )

        path = tmp_path / "test_fused.npz"
        save_fused(result, path)
        loaded = load_fused(path)

        np.testing.assert_array_almost_equal(loaded.positions, result.positions)
        np.testing.assert_array_almost_equal(loaded.colors, result.colors)
        np.testing.assert_array_almost_equal(loaded.confidence, result.confidence)
        assert loaded.coverage == pytest.approx(result.coverage, abs=1e-6)
        assert loaded.num_views == result.num_views
