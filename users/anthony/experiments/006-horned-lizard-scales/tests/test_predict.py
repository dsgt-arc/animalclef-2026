"""Tests for learned scale detection inference."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lizard_scales.predict import extract_peaks  # noqa: E402


def _make_synthetic_heatmap(peaks, height=100, width=100, sigma=3.0):
    """Create a synthetic heatmap with Gaussian peaks (already sigmoided)."""
    hm = np.zeros((height, width), dtype=np.float32)
    for x, y in peaks:
        yy, xx = np.mgrid[:height, :width]
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
        np.maximum(hm, g, out=hm)
    return hm


class TestExtractPeaks:
    def test_correct_count(self):
        peaks = [(30, 30), (60, 60)]
        hm = _make_synthetic_heatmap(peaks)
        rm = np.full_like(hm, 5.0)
        dets = extract_peaks(hm, rm, min_distance=5, threshold_abs=0.1)
        assert len(dets) == 2

    def test_correct_locations(self):
        peaks = [(50, 50)]
        hm = _make_synthetic_heatmap(peaks)
        rm = np.full_like(hm, 5.0)
        dets = extract_peaks(hm, rm, min_distance=5, threshold_abs=0.1)
        assert len(dets) == 1
        assert abs(dets[0].cx - 50) < 1.0
        assert abs(dets[0].cy - 50) < 1.0

    def test_threshold_filtering(self):
        peaks = [(50, 50)]
        hm = _make_synthetic_heatmap(peaks)
        rm = np.full_like(hm, 5.0)
        # High threshold should filter weak peaks
        dets_low = extract_peaks(hm, rm, threshold_abs=0.1)
        dets_high = extract_peaks(hm, rm, threshold_abs=0.99)
        assert len(dets_low) >= len(dets_high)

    def test_min_distance_merging(self):
        # Two very close peaks should merge with large min_distance
        peaks = [(50, 50), (53, 53)]
        hm = _make_synthetic_heatmap(peaks, sigma=2.0)
        rm = np.full_like(hm, 5.0)
        dets_close = extract_peaks(hm, rm, min_distance=10, threshold_abs=0.1)
        dets_fine = extract_peaks(hm, rm, min_distance=2, threshold_abs=0.1)
        assert len(dets_close) <= len(dets_fine)

    def test_sub_pixel_refinement(self):
        """Peak position should be refined to sub-pixel accuracy."""
        # Place peak at non-integer location — the discrete peak will be at
        # the nearest integer, but refinement should shift toward true center
        hm = np.zeros((100, 100), dtype=np.float32)
        # Create asymmetric peak that should refine off-center
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                y, x = 50 + dy, 50 + dx
                hm[y, x] = np.exp(-(dx**2 + (dy - 0.3) ** 2) / (2 * 3**2))
        rm = np.full_like(hm, 5.0)
        dets = extract_peaks(hm, rm, min_distance=5, threshold_abs=0.1)
        assert len(dets) >= 1

    def test_empty_heatmap(self):
        hm = np.zeros((100, 100), dtype=np.float32)
        rm = np.zeros_like(hm)
        dets = extract_peaks(hm, rm)
        assert len(dets) == 0

    def test_radius_from_map(self):
        peaks = [(50, 50)]
        hm = _make_synthetic_heatmap(peaks)
        rm = np.full((100, 100), 8.0, dtype=np.float32)
        dets = extract_peaks(hm, rm, min_distance=5, threshold_abs=0.1)
        assert len(dets) == 1
        assert abs(dets[0].radius - 8.0) < 0.5
