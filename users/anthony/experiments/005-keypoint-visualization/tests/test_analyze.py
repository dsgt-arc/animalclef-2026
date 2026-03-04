"""Tests for analysis functions."""

import json

import pytest

from keypoint_viz.analyze import (
    load_all_keypoints,
    plot_score_distributions,
    plot_spatial_heatmaps,
    plot_threshold_sweep,
)


@pytest.fixture
def sample_data():
    """Synthetic nested dict matching load_all_keypoints output."""
    return {
        "superpoint": {
            "LynxID2025": [
                {
                    "image_id": "img_001",
                    "keypoints": [[100.0, 200.0], [300.0, 400.0]],
                    "keypoint_scores": [0.8, 0.3],
                },
                {
                    "image_id": "img_002",
                    "keypoints": [[50.0, 50.0]],
                    "keypoint_scores": [0.6],
                },
            ],
            "SeaTurtleID2022": [
                {
                    "image_id": "img_003",
                    "keypoints": [[200.0, 100.0], [400.0, 300.0], [150.0, 250.0]],
                    "keypoint_scores": [0.9, 0.5, 0.2],
                },
            ],
        },
        "sift": {
            "LynxID2025": [
                {
                    "image_id": "img_001",
                    "keypoints": [[110.0, 210.0]],
                    "keypoint_scores": [0.05],
                },
            ],
            "SeaTurtleID2022": [
                {
                    "image_id": "img_003",
                    "keypoints": [[210.0, 110.0], [410.0, 310.0]],
                    "keypoint_scores": [0.08, 0.02],
                },
            ],
        },
    }


def test_load_all_keypoints(tmp_path):
    """Create minimal JSON files on disk and verify structure."""
    kp_dir = tmp_path / "keypoints"
    for ext in ["superpoint", "sift"]:
        for sp in ["LynxID2025", "SeaTurtleID2022"]:
            d = kp_dir / ext / sp
            d.mkdir(parents=True)
            entry = {
                "image_id": "test_img",
                "keypoints": [[1.0, 2.0]],
                "keypoint_scores": [0.5],
            }
            with open(d / "test_img.json", "w") as f:
                json.dump(entry, f)

    data = load_all_keypoints(kp_dir)
    assert set(data.keys()) == {"superpoint", "sift"}
    for ext in data:
        assert set(data[ext].keys()) == {"LynxID2025", "SeaTurtleID2022"}
        for sp in data[ext]:
            assert len(data[ext][sp]) == 1
            assert data[ext][sp][0]["image_id"] == "test_img"


def test_plot_score_distributions(sample_data, tmp_path):
    """Score distributions plot is created."""
    path = plot_score_distributions(sample_data, tmp_path)
    assert path.exists()
    assert path.name == "score_distributions.png"


def test_plot_threshold_sweep(sample_data, tmp_path):
    """Threshold sweep plot is created."""
    path = plot_threshold_sweep(sample_data, tmp_path, n_thresholds=10)
    assert path.exists()
    assert path.name == "threshold_sweep.png"


def test_plot_spatial_heatmaps(sample_data, tmp_path):
    """Spatial heatmaps plot is created."""
    path = plot_spatial_heatmaps(sample_data, tmp_path, n_bins=8)
    assert path.exists()
    assert path.name == "spatial_heatmaps.png"
