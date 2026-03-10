"""Tests for scale detection diagnostics."""

import json
import tempfile
from pathlib import Path

from lizard_scales.diagnostics import format_summary, summarize_detections


def _make_detection_json(image_id: str, n_scales: int, median_area: float = 100.0):
    """Create a minimal detection JSON dict."""
    return {
        "image_id": image_id,
        "image_height": 256,
        "image_width": 256,
        "n_scales": n_scales,
        "scales": [
            {
                "cx": i * 10.0,
                "cy": i * 10.0,
                "area": median_area,
                "radius": 5.0,
                "label": "dark",
            }
            for i in range(n_scales)
        ],
        "edges": [],
        "median_area": median_area,
    }


class TestSummarizeDetections:
    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = summarize_detections(Path(tmpdir))
            assert summary["counts"] == []
            assert summary["stats"] == {}

    def test_basic_stats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            for i, n in enumerate([100, 150, 200]):
                data = _make_detection_json(f"img_{i:03d}", n)
                with open(d / f"img_{i:03d}.json", "w") as f:
                    json.dump(data, f)

            summary = summarize_detections(d)
            stats = summary["stats"]
            assert stats["n_images"] == 3
            assert stats["min"] == 100
            assert stats["max"] == 200
            assert stats["median"] == 150.0
            assert summary["flagged_low"] == []
            assert summary["flagged_high"] == []

    def test_flags_low(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            data = _make_detection_json("under", 10)
            with open(d / "under.json", "w") as f:
                json.dump(data, f)

            summary = summarize_detections(d, expected_min=50)
            assert len(summary["flagged_low"]) == 1
            assert summary["flagged_low"][0][0] == "under"

    def test_flags_high(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            data = _make_detection_json("over", 2000)
            with open(d / "over.json", "w") as f:
                json.dump(data, f)

            summary = summarize_detections(d, expected_max=400)
            assert len(summary["flagged_high"]) == 1
            assert summary["flagged_high"][0][0] == "over"

    def test_sorted_by_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            for name, n in [("c", 300), ("a", 50), ("b", 150)]:
                data = _make_detection_json(name, n)
                with open(d / f"{name}.json", "w") as f:
                    json.dump(data, f)

            summary = summarize_detections(d)
            counts = [c[1] for c in summary["counts"]]
            assert counts == [50, 150, 300]


class TestFormatSummary:
    def test_empty(self):
        text = format_summary(
            {"counts": [], "flagged_low": [], "flagged_high": [], "stats": {}}
        )
        assert "No detection files found" in text

    def test_format_with_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            for i, n in enumerate([100, 200, 300]):
                data = _make_detection_json(f"img_{i}", n)
                with open(d / f"img_{i}.json", "w") as f:
                    json.dump(data, f)

            summary = summarize_detections(d)
            text = format_summary(summary)
            assert "3 images" in text
            assert "mean" in text
            assert "median" in text
