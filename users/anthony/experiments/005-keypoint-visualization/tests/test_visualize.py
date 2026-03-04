"""Tests for visualization functions."""

import numpy as np
import pytest
from PIL import Image

from keypoint_viz.visualize import draw_keypoints_overlay, draw_comparison_grid


@pytest.fixture
def dummy_image():
    return Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))


@pytest.fixture
def dummy_keypoints():
    return np.array([[10.0, 20.0], [50.0, 50.0], [80.0, 30.0]])


@pytest.fixture
def dummy_scores():
    return np.array([0.9, 0.5, 0.1])


def test_overlay_returns_figure(dummy_image, dummy_keypoints, dummy_scores):
    """Overlay without output_path returns an open figure."""
    fig = draw_keypoints_overlay(dummy_image, dummy_keypoints, dummy_scores, "test")
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_overlay_saves_and_returns_none(
    dummy_image, dummy_keypoints, dummy_scores, tmp_path
):
    """Overlay with output_path saves file and returns None."""
    out = tmp_path / "overlay.png"
    result = draw_keypoints_overlay(
        dummy_image, dummy_keypoints, dummy_scores, "test", output_path=out
    )
    assert result is None
    assert out.exists()


def test_overlay_top_k(dummy_image, dummy_keypoints, dummy_scores):
    """Top-k filtering shows fewer keypoints."""
    fig = draw_keypoints_overlay(
        dummy_image, dummy_keypoints, dummy_scores, "test", top_k=1
    )
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_overlay_empty_keypoints(dummy_image):
    """Handles empty keypoints without error."""
    fig = draw_keypoints_overlay(dummy_image, np.empty((0, 2)), np.empty(0), "test")
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_comparison_grid_saves(dummy_image, dummy_keypoints, dummy_scores, tmp_path):
    """Comparison grid saves to file."""
    results = {
        "extractor_a": {"keypoints": dummy_keypoints, "keypoint_scores": dummy_scores},
        "extractor_b": {"keypoints": dummy_keypoints, "keypoint_scores": dummy_scores},
    }
    out = tmp_path / "grid.png"
    result = draw_comparison_grid(dummy_image, results, output_path=out)
    assert result is None
    assert out.exists()


def test_comparison_grid_returns_figure(dummy_image, dummy_keypoints, dummy_scores):
    """Comparison grid without output_path returns open figure."""
    results = {
        "ext": {"keypoints": dummy_keypoints, "keypoint_scores": dummy_scores},
    }
    fig = draw_comparison_grid(dummy_image, results)
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_comparison_grid_2x2_layout(dummy_image, dummy_keypoints, dummy_scores):
    """3 extractors produce a 2x2 grid (4 panels)."""
    results = {
        f"ext_{i}": {"keypoints": dummy_keypoints, "keypoint_scores": dummy_scores}
        for i in range(3)
    }
    fig = draw_comparison_grid(dummy_image, results)
    assert fig is not None
    assert len(fig.axes) == 4
    import matplotlib.pyplot as plt

    plt.close(fig)
