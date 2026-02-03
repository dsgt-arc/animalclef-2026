"""Tests for quality metrics."""

import pytest
import torch


class TestSharpness:
    """Tests for sharpness computation."""

    def test_compute_sharpness_shape(self):
        """compute_sharpness should return correct shape."""
        from lynx_stitching.stitching.quality import compute_sharpness

        texture = torch.rand(1, 64, 64, 3)
        sharpness = compute_sharpness(texture)

        assert sharpness.shape == (1, 64, 64)

    def test_compute_sharpness_unbatched(self):
        """compute_sharpness should work with unbatched input."""
        from lynx_stitching.stitching.quality import compute_sharpness

        texture = torch.rand(64, 64, 3)
        sharpness = compute_sharpness(texture)

        assert sharpness.shape == (64, 64)

    def test_compute_sharpness_range(self):
        """compute_sharpness should return values in [0, 1]."""
        from lynx_stitching.stitching.quality import compute_sharpness

        texture = torch.rand(1, 64, 64, 3)
        sharpness = compute_sharpness(texture)

        assert sharpness.min() >= 0.0
        assert sharpness.max() <= 1.0

    def test_compute_sharpness_uniform_low(self):
        """Uniform texture should have low sharpness."""
        from lynx_stitching.stitching.quality import compute_sharpness

        # Uniform gray texture
        texture = torch.ones(1, 64, 64, 3) * 0.5
        sharpness = compute_sharpness(texture)

        # Sharpness should be relatively low for uniform texture
        # (may not be exactly 0 due to normalization)
        assert sharpness.mean() < 0.5


class TestViewAngle:
    """Tests for view angle weighting."""

    def test_compute_view_angle_frontal(self):
        """Frontal normals should get high weight."""
        from lynx_stitching.stitching.quality import compute_view_angle_weight

        # Normals pointing towards camera (0, 0, 1)
        normals = torch.zeros(64, 64, 3)
        normals[:, :, 2] = 1.0  # All facing camera

        view_dir = torch.tensor([0.0, 0.0, 1.0])

        weight = compute_view_angle_weight(normals, view_dir)

        assert weight.shape == (64, 64)
        assert torch.allclose(weight, torch.ones_like(weight))

    def test_compute_view_angle_backfacing(self):
        """Backfacing normals should get zero weight."""
        from lynx_stitching.stitching.quality import compute_view_angle_weight

        # Normals pointing away from camera
        normals = torch.zeros(64, 64, 3)
        normals[:, :, 2] = -1.0  # All facing away

        view_dir = torch.tensor([0.0, 0.0, 1.0])

        weight = compute_view_angle_weight(normals, view_dir)

        assert torch.allclose(weight, torch.zeros_like(weight))

    def test_compute_view_angle_oblique(self):
        """Oblique normals should get intermediate weight."""
        from lynx_stitching.stitching.quality import compute_view_angle_weight

        # Normals at 45 degrees
        normals = torch.zeros(64, 64, 3)
        normals[:, :, 1] = 0.707  # y component
        normals[:, :, 2] = 0.707  # z component

        view_dir = torch.tensor([0.0, 0.0, 1.0])

        weight = compute_view_angle_weight(normals, view_dir)

        # cos(45°) ≈ 0.707
        assert weight.mean() == pytest.approx(0.707, rel=0.01)


class TestBoundaryDistance:
    """Tests for boundary distance computation."""

    def test_compute_boundary_distance_shape(self):
        """compute_boundary_distance should return correct shape."""
        from lynx_stitching.stitching.quality import compute_boundary_distance

        mask = torch.ones(64, 64)
        weight = compute_boundary_distance(mask)

        assert weight.shape == (64, 64)

    def test_compute_boundary_distance_empty(self):
        """Empty mask should give zero weight."""
        from lynx_stitching.stitching.quality import compute_boundary_distance

        mask = torch.zeros(64, 64)
        weight = compute_boundary_distance(mask)

        assert torch.allclose(weight, torch.zeros_like(weight))

    def test_compute_boundary_distance_full(self):
        """Full mask should have high weight in center."""
        from lynx_stitching.stitching.quality import compute_boundary_distance

        mask = torch.ones(64, 64)
        weight = compute_boundary_distance(mask)

        # Center should have higher or equal weight compared to edges
        # With a full mask, distance transform from boundary gives higher
        # values to interior pixels
        center_weight = weight[32, 32]
        edge_weight = weight[0, 0]

        # The center should be at least as weighted as edges
        assert center_weight >= edge_weight


class TestCombinedQuality:
    """Tests for combined quality metrics."""

    def test_compute_quality_weights_returns_metrics(self):
        """compute_quality_weights should return QualityMetrics."""
        from lynx_stitching.stitching.quality import (
            compute_quality_weights,
            QualityMetrics,
        )

        texture = torch.rand(1, 64, 64, 3)
        visibility = torch.ones(1, 64, 64, 1)

        metrics = compute_quality_weights(texture, visibility)

        assert isinstance(metrics, QualityMetrics)
        assert metrics.sharpness is not None
        assert metrics.view_angle is not None
        assert metrics.boundary_distance is not None
        assert metrics.combined is not None

    def test_compute_quality_weights_respects_visibility(self):
        """Combined weight should be zero where not visible."""
        from lynx_stitching.stitching.quality import compute_quality_weights

        texture = torch.rand(1, 64, 64, 3)
        visibility = torch.zeros(1, 64, 64, 1)

        metrics = compute_quality_weights(texture, visibility)

        assert torch.allclose(metrics.combined, torch.zeros_like(metrics.combined))
