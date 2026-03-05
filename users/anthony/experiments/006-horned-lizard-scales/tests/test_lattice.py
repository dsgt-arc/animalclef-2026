"""Tests for lattice building, filtering, and classification."""

import tempfile
from pathlib import Path

import numpy as np

from lizard_scales.detect import ScaleDetection
from lizard_scales.lattice import (
    build_lattice,
    classify_dark_light,
    extract_largest_component,
    lattice_to_json,
    load_lattice,
    median_filter_detections,
    save_lattice,
)


def _make_grid_detections(rows=4, cols=4, spacing=30.0, area=100.0):
    """Create a grid of detections simulating a regular scale lattice."""
    dets = []
    for r in range(rows):
        for c in range(cols):
            dets.append(
                ScaleDetection(
                    cx=50.0 + c * spacing,
                    cy=50.0 + r * spacing,
                    area=area,
                    radius=float(np.sqrt(area / np.pi)),
                )
            )
    return dets


def _make_grid_with_outlier():
    """Grid of 9 detections plus one far-away outlier."""
    dets = _make_grid_detections(rows=3, cols=3, spacing=30.0, area=100.0)
    # Outlier far away with very different area
    dets.append(ScaleDetection(cx=500.0, cy=500.0, area=5000.0, radius=40.0))
    return dets


class TestBuildLattice:
    def test_grid_produces_edges(self):
        dets = _make_grid_detections(rows=3, cols=3)
        edges = build_lattice(dets)
        assert len(edges) > 0

    def test_fewer_than_3_returns_empty(self):
        dets = _make_grid_detections(rows=1, cols=2)
        edges = build_lattice(dets)
        assert edges == []

    def test_edges_are_undirected(self):
        dets = _make_grid_detections(rows=3, cols=3)
        edges = build_lattice(dets)
        for i, j in edges:
            assert i < j  # canonical order

    def test_area_ratio_filter(self):
        dets = [
            ScaleDetection(cx=0.0, cy=0.0, area=100.0, radius=5.0),
            ScaleDetection(cx=10.0, cy=0.0, area=100.0, radius=5.0),
            ScaleDetection(cx=5.0, cy=10.0, area=1000.0, radius=18.0),  # 10× area ratio
        ]
        edges = build_lattice(dets, area_ratio_max=2.0)
        # Only the edge between the two similar-area nodes should survive
        for i, j in edges:
            ratio = max(dets[i].area, dets[j].area) / min(dets[i].area, dets[j].area)
            assert ratio <= 2.0

    def test_max_edge_length_filter(self):
        dets = _make_grid_detections(rows=3, cols=3, spacing=30.0)
        # Add far-away point
        dets.append(ScaleDetection(cx=500.0, cy=500.0, area=100.0, radius=5.6))
        edges = build_lattice(dets, max_edge_length=50.0)
        points = np.array([[d.cx, d.cy] for d in dets])
        for i, j in edges:
            dist = np.sqrt(
                (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
            )
            assert dist <= 50.0


class TestExtractLargestComponent:
    def test_single_component(self):
        dets = _make_grid_detections(rows=3, cols=3)
        edges = build_lattice(dets)
        filtered_dets, filtered_edges = extract_largest_component(dets, edges)
        assert len(filtered_dets) == len(dets)

    def test_removes_outlier(self):
        dets = _make_grid_with_outlier()
        edges = build_lattice(dets, area_ratio_max=2.0)
        filtered_dets, filtered_edges = extract_largest_component(dets, edges)
        # Outlier at (500, 500) should be excluded
        assert len(filtered_dets) < len(dets)
        for d in filtered_dets:
            assert d.cx < 200  # all grid points are < 200

    def test_reindexes_edges(self):
        dets = _make_grid_with_outlier()
        edges = build_lattice(dets, area_ratio_max=2.0)
        filtered_dets, filtered_edges = extract_largest_component(dets, edges)
        n = len(filtered_dets)
        for i, j in filtered_edges:
            assert 0 <= i < n
            assert 0 <= j < n

    def test_empty_input(self):
        dets, edges = extract_largest_component([], [])
        assert dets == []
        assert edges == []


class TestMedianFilter:
    def test_removes_outlier_areas(self):
        dets = [
            ScaleDetection(cx=0.0, cy=0.0, area=100.0, radius=5.0),
            ScaleDetection(cx=10.0, cy=0.0, area=120.0, radius=6.0),
            ScaleDetection(cx=20.0, cy=0.0, area=90.0, radius=5.0),
            ScaleDetection(cx=30.0, cy=0.0, area=10000.0, radius=56.0),  # huge
            ScaleDetection(cx=40.0, cy=0.0, area=1.0, radius=0.5),  # tiny
        ]
        filtered = median_filter_detections(dets)
        areas = [d.area for d in filtered]
        # Median is 100, so bounds are [30, 300] — huge and tiny should be gone
        assert 10000.0 not in areas
        assert 1.0 not in areas
        assert len(filtered) == 3

    def test_empty_input(self):
        assert median_filter_detections([]) == []


class TestClassifyDarkLight:
    def test_classifies_on_synthetic(self):
        # Image with left half dark, right half light
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[:, :100] = 50  # dark left
        image[:, 100:] = 200  # light right

        dets = [
            ScaleDetection(cx=50.0, cy=50.0, area=100.0, radius=5.0),  # dark half
            ScaleDetection(cx=150.0, cy=50.0, area=100.0, radius=5.0),  # light half
        ]
        classify_dark_light(image, dets)
        assert dets[0].label == "dark"
        assert dets[1].label == "light"

    def test_grayscale_input(self):
        gray = np.zeros((100, 200), dtype=np.uint8)
        gray[:, :100] = 50
        gray[:, 100:] = 200

        dets = [
            ScaleDetection(cx=50.0, cy=50.0, area=100.0, radius=5.0),
            ScaleDetection(cx=150.0, cy=50.0, area=100.0, radius=5.0),
        ]
        classify_dark_light(gray, dets)
        assert dets[0].label == "dark"
        assert dets[1].label == "light"

    def test_empty_detections(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        classify_dark_light(image, [])  # should not raise


class TestSerialization:
    def test_to_json(self):
        dets = [
            ScaleDetection(cx=10.0, cy=20.0, area=100.0, radius=5.64, label="dark"),
            ScaleDetection(cx=30.0, cy=40.0, area=120.0, radius=6.18, label="light"),
        ]
        edges = [(0, 1)]
        data = lattice_to_json("test_img", dets, edges, (256, 256))

        assert data["image_id"] == "test_img"
        assert data["n_scales"] == 2
        assert len(data["scales"]) == 2
        assert data["scales"][0]["label"] == "dark"
        assert data["edges"] == [[0, 1]]
        assert data["median_area"] > 0

    def test_save_load_roundtrip(self):
        dets = [ScaleDetection(cx=10.0, cy=20.0, area=100.0, radius=5.64, label="dark")]
        data = lattice_to_json("roundtrip", dets, [], (128, 128))

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.json"
            save_lattice(path, data)
            loaded = load_lattice(path)
            assert loaded["image_id"] == "roundtrip"
            assert len(loaded["scales"]) == 1
            assert loaded["scales"][0]["label"] == "dark"
