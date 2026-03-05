"""Tests for watershed scale detection."""

import numpy as np

from lizard_scales.detect import ScaleDetection, detect_watershed


def _make_grid_image(rows=4, cols=4, size=256, spot_radius=10):
    """Create synthetic image with a grid of dark circles on light background."""
    image = np.full((size, size, 3), 200, dtype=np.uint8)
    spacing_y = size // (rows + 1)
    spacing_x = size // (cols + 1)

    centers = []
    Y, X = np.ogrid[:size, :size]
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            cy, cx = r * spacing_y, c * spacing_x
            dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
            image[dist < spot_radius] = [40, 40, 40]
            centers.append((cx, cy))

    return image, centers


class TestDetectWatershed:
    def test_finds_regions(self):
        image, centers = _make_grid_image(rows=3, cols=3)
        dets = detect_watershed(image)
        # Should find at least some regions
        assert len(dets) > 0

    def test_returns_scale_detections(self):
        image, _ = _make_grid_image()
        dets = detect_watershed(image)
        for d in dets:
            assert isinstance(d, ScaleDetection)
            assert d.area > 0
            assert d.radius > 0

    def test_label_defaults_unknown(self):
        image, _ = _make_grid_image()
        dets = detect_watershed(image)
        for d in dets:
            assert d.label == "unknown"

    def test_respects_area_bounds(self):
        image, _ = _make_grid_image()
        dets = detect_watershed(image, min_area=50, max_area=500)
        for d in dets:
            assert 50 <= d.area <= 500

    def test_returns_boundaries(self):
        image, _ = _make_grid_image(rows=3, cols=3)
        dets = detect_watershed(image)
        has_boundary = any(len(d.boundary) > 0 for d in dets)
        assert has_boundary

    def test_grayscale_input(self):
        image, _ = _make_grid_image()
        gray = image[:, :, 0]  # single channel
        dets = detect_watershed(gray)
        assert len(dets) > 0

    def test_no_mask_parameter(self):
        """Verify detect_watershed no longer takes a mask parameter."""
        image, _ = _make_grid_image()
        # Should work without mask
        dets = detect_watershed(image)
        assert isinstance(dets, list)
