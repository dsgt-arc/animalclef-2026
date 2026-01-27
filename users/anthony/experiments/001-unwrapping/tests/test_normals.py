"""Tests for surface normal estimation."""

import numpy as np
import pytest
import torch


class TestNormalEstimator:
    """Tests for NormalEstimator class."""

    def test_import(self):
        """Test that module can be imported."""
        from unwrapping.normals import NormalEstimator, visualize_normals

        assert NormalEstimator is not None
        assert visualize_normals is not None

    def test_estimator_initialization(self):
        """Test estimator can be initialized without loading model."""
        from unwrapping.normals import NormalEstimator

        estimator = NormalEstimator(device="cpu")
        assert estimator.device == "cpu"
        assert estimator.model_name == "metric3d_vit_small"
        # Model should not be loaded yet (lazy loading)
        assert estimator._model is None

    def test_pad_to_canonical(self):
        """Test padding to canonical size."""
        from unwrapping.normals import NormalEstimator

        estimator = NormalEstimator(device="cpu")

        # Create test image tensor (C, H, W)
        image = torch.rand(3, 480, 640)

        padded, info = estimator._pad_to_canonical(image, canonical_size=(616, 1064))

        # Check output shape matches canonical size
        assert padded.shape == (3, 616, 1064)

        # Check padding info
        assert info["original_size"] == (480, 640)
        assert "pad_top" in info
        assert "pad_left" in info
        assert "scale" in info

    def test_unpad_normals(self):
        """Test unpadding and resizing normals."""
        from unwrapping.normals import NormalEstimator

        estimator = NormalEstimator(device="cpu")

        # Create mock normal map at canonical size
        normals = torch.randn(3, 616, 1064)

        # Create padding info
        padding_info = {
            "original_size": (480, 640),
            "scaled_size": (462, 616),  # Scaled to fit 616x1064
            "pad_top": 77,
            "pad_left": 224,
            "scale": 0.9625,
        }

        unpadded = estimator._unpad_normals(normals, padding_info)

        # Check output shape matches original
        assert unpadded.shape == (3, 480, 640)

        # Check normals are normalized (unit vectors)
        norm = torch.norm(unpadded, dim=0)
        assert torch.allclose(norm, torch.ones_like(norm), atol=1e-5)

    def test_visualize_normals(self):
        """Test normal visualization."""
        from unwrapping.normals import visualize_normals

        # Create mock normals in [-1, 1] range
        normals = np.random.rand(100, 100, 3) * 2 - 1

        vis = visualize_normals(normals)

        # Check output shape
        assert vis.shape == (100, 100, 3)
        # Check dtype
        assert vis.dtype == np.uint8
        # Check range
        assert vis.min() >= 0
        assert vis.max() <= 255


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
class TestNormalEstimatorGPU:
    """GPU-dependent tests for NormalEstimator."""

    def test_estimate_synthetic(self):
        """Test normal estimation on synthetic image."""
        from unwrapping.normals import NormalEstimator

        estimator = NormalEstimator(device="cuda")

        # Create synthetic image
        image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)

        normals = estimator.estimate(image)

        # Check output shape
        assert normals.shape == (480, 640, 3)
        # Check dtype
        assert normals.dtype == np.float32 or normals.dtype == np.float64
