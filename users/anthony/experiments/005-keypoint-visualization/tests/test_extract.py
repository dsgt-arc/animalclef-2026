"""Tests for keypoint extraction."""

import numpy as np
import pytest
from PIL import Image

from keypoint_viz.extract import (
    build_extractor,
    extract_keypoints,
    keypoints_to_json,
    EXTRACTORS,
)


@pytest.fixture(scope="session")
def synthetic_image():
    """Create a 256x256 synthetic image with texture for keypoint detection."""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    # Add some high-contrast features (corners, edges)
    arr[50:60, 50:60] = 255
    arr[100:110, 100:110] = 0
    arr[150:200, 150:200] = [255, 0, 0]
    return Image.fromarray(arr)


@pytest.fixture(scope="session")
def extraction_results(synthetic_image):
    """Extract keypoints once per extractor for all tests."""
    return {
        name: extract_keypoints(synthetic_image, name, device="cpu")
        for name in EXTRACTORS
    }


@pytest.mark.parametrize("extractor_name", list(EXTRACTORS.keys()))
def test_extract_keypoints_output_keys(extraction_results, extractor_name):
    """Verify output dict has expected keys."""
    result = extraction_results[extractor_name]

    assert "keypoints" in result
    assert "keypoint_scores" in result
    assert "image_size" in result
    assert "num_keypoints" in result


@pytest.mark.parametrize("extractor_name", list(EXTRACTORS.keys()))
def test_extract_keypoints_shapes(extraction_results, extractor_name):
    """Verify output shapes are consistent."""
    result = extraction_results[extractor_name]

    n = result["num_keypoints"]
    assert result["keypoints"].shape == (n, 2)
    assert result["keypoint_scores"].shape == (n,)
    assert len(result["image_size"]) == 2


@pytest.mark.parametrize("extractor_name", list(EXTRACTORS.keys()))
def test_zero_score_filtered(extraction_results, extractor_name):
    """Verify that zero-score padded keypoints are filtered out."""
    result = extraction_results[extractor_name]
    assert np.all(result["keypoint_scores"] > 0)


@pytest.mark.parametrize("extractor_name", list(EXTRACTORS.keys()))
def test_keypoints_to_json(extraction_results, extractor_name):
    """Verify JSON serialization format."""
    result = extraction_results[extractor_name]
    json_data = keypoints_to_json("test_id", extractor_name, result)

    assert json_data["image_id"] == "test_id"
    assert json_data["extractor"] == extractor_name
    assert len(json_data["image_size"]) == 2
    assert json_data["num_keypoints"] == result["num_keypoints"]
    assert len(json_data["keypoints"]) == result["num_keypoints"]

    if result["num_keypoints"] > 0:
        kp = json_data["keypoints"][0]
        assert "x" in kp
        assert "y" in kp
        assert "score" in kp

    stats = json_data["score_stats"]
    for key in ("min", "max", "mean", "std"):
        assert key in stats


def test_unknown_extractor():
    """Verify error on unknown extractor name."""
    img = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match="Unknown extractor"):
        extract_keypoints(img, "nonexistent")


def test_prebuilt_extractor(synthetic_image):
    """Verify passing a pre-built extractor skips rebuild."""
    ext = build_extractor("superpoint", device="cpu")
    r1 = extract_keypoints(synthetic_image, "superpoint", extractor=ext)
    r2 = extract_keypoints(synthetic_image, "superpoint", extractor=ext)
    # Same extractor instance, same image → same results
    np.testing.assert_array_equal(r1["keypoints"], r2["keypoints"])
