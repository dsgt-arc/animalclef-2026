"""Tests for visualization functions."""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from lizard_scales.detect import ScaleDetection
from lizard_scales.visualize import (
    draw_lattice_debug,
    draw_lattice_overlay,
    draw_scale_overlay,
)


def _make_image(h=256, w=256):
    return np.random.RandomState(0).randint(0, 255, (h, w, 3), dtype=np.uint8)


def _make_detections(n=5):
    return [
        ScaleDetection(
            cx=float(i * 40 + 20),
            cy=float(i * 40 + 20),
            area=100.0,
            radius=5.0,
            label="dark" if i % 2 == 0 else "light",
        )
        for i in range(n)
    ]


class TestDrawScaleOverlay:
    def test_returns_figure(self):
        fig = draw_scale_overlay(_make_image(), _make_detections())
        assert fig is not None

    def test_empty_detections(self):
        fig = draw_scale_overlay(_make_image(), [])
        assert fig is not None

    def test_saves_to_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "overlay.png"
            draw_scale_overlay(_make_image(), _make_detections(), output_path=path)
            assert path.exists()


class TestDrawLatticeOverlay:
    def test_returns_figure(self):
        dets = _make_detections(4)
        edges = [(0, 1), (1, 2), (2, 3)]
        fig = draw_lattice_overlay(_make_image(), dets, edges)
        assert fig is not None

    def test_empty(self):
        fig = draw_lattice_overlay(_make_image(), [], [])
        assert fig is not None

    def test_saves_to_file(self):
        dets = _make_detections(3)
        edges = [(0, 1), (1, 2)]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "lattice.png"
            draw_lattice_overlay(_make_image(), dets, edges, output_path=path)
            assert path.exists()


class TestDrawLatticeDebug:
    def test_returns_figure(self):
        all_dets = _make_detections(8)
        filtered = all_dets[:6]
        lattice = all_dets[:4]
        edges = [(0, 1), (1, 2), (2, 3)]
        fig = draw_lattice_debug(_make_image(), all_dets, filtered, lattice, edges)
        assert fig is not None

    def test_saves_to_file(self):
        all_dets = _make_detections(5)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "debug.png"
            draw_lattice_debug(
                _make_image(),
                all_dets,
                all_dets[:3],
                all_dets[:2],
                [(0, 1)],
                output_path=path,
            )
            assert path.exists()
