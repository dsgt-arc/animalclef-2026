"""Tests for watershed scale detection."""

import numpy as np

from lizard_scales.detect import (
    ScaleDetection,
    _nms_dedup,
    detect_watershed,
    detect_watershed_tiled,
)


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

    def test_grayscale_input(self):
        image, _ = _make_grid_image()
        gray = image[:, :, 0]  # single channel
        dets = detect_watershed(gray)
        assert len(dets) > 0

    def test_with_mask(self):
        """Watershed should only detect within masked region."""
        image, _ = _make_grid_image(rows=4, cols=4, size=256)
        # Mask covers only top-left quadrant
        mask = np.zeros((256, 256), dtype=bool)
        mask[:128, :128] = True
        dets = detect_watershed(image, mask=mask)
        for d in dets:
            assert d.cx < 140  # some tolerance for centroid near edge
            assert d.cy < 140

    def test_mask_no_coverage(self):
        """Empty mask should return no detections."""
        image, _ = _make_grid_image()
        mask = np.zeros(image.shape[:2], dtype=bool)
        dets = detect_watershed(image, mask=mask)
        assert len(dets) == 0


class TestNmsDedup:
    def test_removes_nearby_duplicates(self):
        dets = [
            ScaleDetection(cx=10.0, cy=10.0, area=100.0, radius=5.0),
            ScaleDetection(cx=12.0, cy=12.0, area=80.0, radius=4.0),  # within 8px
            ScaleDetection(cx=50.0, cy=50.0, area=90.0, radius=5.0),  # far away
        ]
        kept = _nms_dedup(dets, overlap_radius=8.0)
        assert len(kept) == 2
        # Larger area should be kept
        areas = [d.area for d in kept]
        assert 100.0 in areas
        assert 90.0 in areas

    def test_keeps_all_distant(self):
        dets = [
            ScaleDetection(cx=0.0, cy=0.0, area=100.0, radius=5.0),
            ScaleDetection(cx=100.0, cy=0.0, area=100.0, radius=5.0),
            ScaleDetection(cx=200.0, cy=0.0, area=100.0, radius=5.0),
        ]
        kept = _nms_dedup(dets, overlap_radius=8.0)
        assert len(kept) == 3

    def test_empty_input(self):
        assert _nms_dedup([]) == []

    def test_single_detection(self):
        dets = [ScaleDetection(cx=10.0, cy=10.0, area=100.0, radius=5.0)]
        assert len(_nms_dedup(dets)) == 1


class TestDetectWatershedTiled:
    def test_small_image_no_tiling(self):
        """Image smaller than tile_size should work without tiling."""
        image, _ = _make_grid_image(rows=3, cols=3, size=256)
        dets = detect_watershed_tiled(image, tile_size=512)
        assert len(dets) > 0

    def test_tiling_produces_results(self):
        """Large image should be tiled and still produce detections."""
        image, _ = _make_grid_image(rows=6, cols=6, size=600, spot_radius=12)
        dets = detect_watershed_tiled(image, tile_size=256, overlap=64)
        assert len(dets) > 0

    def test_tiling_with_mask(self):
        """Tiled detection with mask should restrict to masked area."""
        image, _ = _make_grid_image(rows=6, cols=6, size=600, spot_radius=12)
        mask = np.zeros((600, 600), dtype=bool)
        mask[:300, :300] = True  # top-left quadrant
        dets = detect_watershed_tiled(image, mask=mask, tile_size=256, overlap=64)
        for d in dets:
            assert d.cx < 320
            assert d.cy < 320
