"""Tests for training utilities: heatmap generation, focal loss, dataset."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lizard_scales.train import (  # noqa: E402
    _estimate_radii,
    _render_gaussian_heatmap,
    _render_radius_map,
    gaussian_focal_loss,
)


class TestRenderGaussianHeatmap:
    def test_peaks_at_one(self):
        points = np.array([[50.0, 50.0], [100.0, 100.0]])
        hm = _render_gaussian_heatmap(points, 200, 200, sigma=5.0)
        assert hm[50, 50] == pytest.approx(1.0, abs=1e-5)
        assert hm[100, 100] == pytest.approx(1.0, abs=1e-5)

    def test_falloff(self):
        points = np.array([[50.0, 50.0]])
        hm = _render_gaussian_heatmap(points, 100, 100, sigma=5.0)
        # Peak at center
        assert hm[50, 50] == pytest.approx(1.0, abs=1e-5)
        # Falls off away from center
        assert hm[50, 55] < 1.0
        assert hm[50, 60] < hm[50, 55]

    def test_empty_points_returns_zeros(self):
        hm = _render_gaussian_heatmap(np.empty((0, 2)), 100, 100)
        assert hm.shape == (100, 100)
        assert hm.sum() == 0.0

    def test_edge_points_no_clipping(self):
        """Points near image edges should still have proper Gaussian peaks."""
        points = np.array([[2.0, 2.0]])
        hm = _render_gaussian_heatmap(points, 100, 100, sigma=5.0)
        assert hm[2, 2] == pytest.approx(1.0, abs=1e-5)

    def test_maximum_not_sum(self):
        """Overlapping Gaussians should be combined with max, not sum."""
        points = np.array([[50.0, 50.0], [52.0, 50.0]])
        hm = _render_gaussian_heatmap(points, 100, 100, sigma=5.0)
        # Peak should still be 1.0, not 2.0
        assert hm.max() == pytest.approx(1.0, abs=1e-5)


class TestRenderRadiusMap:
    def test_value_at_point(self):
        points = np.array([[50.0, 50.0]])
        radii = np.array([10.0])
        rm = _render_radius_map(points, radii, 100, 100, sigma=5.0)
        assert rm[50, 50] == pytest.approx(10.0)

    def test_zero_away_from_points(self):
        points = np.array([[50.0, 50.0]])
        radii = np.array([10.0])
        rm = _render_radius_map(points, radii, 100, 100, sigma=5.0)
        assert rm[0, 0] == 0.0

    def test_empty_returns_zeros(self):
        rm = _render_radius_map(np.empty((0, 2)), np.array([]), 100, 100)
        assert rm.sum() == 0.0


class TestEstimateRadii:
    def test_single_point(self):
        radii = _estimate_radii(np.array([[0.0, 0.0]]))
        assert len(radii) == 1
        assert radii[0] == 10.0  # default

    def test_grid_points(self):
        points = np.array([[0, 0], [20, 0], [0, 20], [20, 20]], dtype=np.float32)
        radii = _estimate_radii(points)
        assert len(radii) == 4
        assert radii[0] == pytest.approx(10.0)  # 20/2


class TestGaussianFocalLoss:
    def test_perfect_prediction_near_zero(self):
        """Perfect prediction should give near-zero loss."""
        target = torch.zeros(1, 1, 10, 10)
        target[0, 0, 5, 5] = 1.0
        # Large positive logit at peak, large negative elsewhere
        pred = torch.full((1, 1, 10, 10), -10.0)
        pred[0, 0, 5, 5] = 10.0
        loss = gaussian_focal_loss(pred, target)
        assert loss.item() < 0.01

    def test_all_background_zero(self):
        """All-zero target with all-negative pred → near zero loss."""
        target = torch.zeros(1, 1, 10, 10)
        pred = torch.full((1, 1, 10, 10), -10.0)
        loss = gaussian_focal_loss(pred, target)
        assert loss.item() < 0.01

    def test_wrong_prediction_high_loss(self):
        """Wrong prediction should give high loss."""
        target = torch.zeros(1, 1, 10, 10)
        target[0, 0, 5, 5] = 1.0
        # Negative logit at peak → should be high loss
        pred = torch.full((1, 1, 10, 10), -10.0)
        loss = gaussian_focal_loss(pred, target)
        assert loss.item() > 1.0

    def test_returns_scalar(self):
        target = torch.zeros(1, 1, 5, 5)
        pred = torch.zeros(1, 1, 5, 5)
        loss = gaussian_focal_loss(pred, target)
        assert loss.dim() == 0
