"""Tests for color_norm.py — grayscale detection, stats, affine normalization."""

import numpy as np

from gaussian_fusion.color_norm import (
    compute_foreground_stats,
    detect_grayscale,
    normalize_colors,
)


class TestDetectGrayscale:
    def test_pure_gray_is_grayscale(self):
        """Uniform gray image detected as grayscale."""
        img = np.full((64, 64, 3), 0.5, dtype=np.float32)
        assert detect_grayscale(img) is True

    def test_color_image_not_grayscale(self):
        """Saturated color image detected as non-grayscale."""
        img = np.zeros((64, 64, 3), dtype=np.float32)
        img[:, :, 0] = 0.8  # strong red channel
        img[:, :, 1] = 0.2
        img[:, :, 2] = 0.1
        assert detect_grayscale(img) is False

    def test_near_gray_with_low_chroma(self):
        """Slightly tinted gray should be grayscale at default threshold."""
        img = np.full((64, 64, 3), 0.5, dtype=np.float32)
        img[:, :, 0] += 0.005  # tiny tint
        assert detect_grayscale(img) is True

    def test_chw_format(self):
        """CHW input format handled correctly."""
        img = np.full((3, 64, 64), 0.5, dtype=np.float32)
        assert detect_grayscale(img) is True

    def test_with_mask(self):
        """Mask restricts computation to foreground."""
        img = np.zeros((64, 64, 3), dtype=np.float32)
        # Background is colorful
        img[:32, :, 0] = 0.9
        img[:32, :, 1] = 0.1
        # Foreground is gray
        img[32:, :] = 0.5

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[32:, :] = 1

        assert detect_grayscale(img, mask=mask) is True
        assert detect_grayscale(img, mask=None) is False

    def test_empty_mask_returns_true(self):
        """All-zero mask → no pixels → returns True (conservative)."""
        img = np.full((32, 32, 3), 0.5, dtype=np.float32)
        mask = np.zeros((32, 32), dtype=np.uint8)
        assert detect_grayscale(img, mask=mask) is True

    def test_torch_tensor_input(self):
        """Torch tensor input works."""
        import torch

        img = torch.full((3, 64, 64), 0.5)
        assert detect_grayscale(img) is True


class TestComputeForegroundStats:
    def test_uniform_image(self):
        """Uniform image → mean = value, std ≈ 0."""
        img = np.full((64, 64, 3), 0.5, dtype=np.float32)
        mean, std = compute_foreground_stats(img)
        np.testing.assert_allclose(mean, [0.5, 0.5, 0.5], atol=1e-5)
        assert all(s < 0.001 for s in std)

    def test_with_mask(self):
        """Stats computed only over foreground."""
        img = np.zeros((64, 64, 3), dtype=np.float32)
        img[:32, :] = 0.2  # background
        img[32:, :] = 0.8  # foreground

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[32:, :] = 1

        mean, _ = compute_foreground_stats(img, mask=mask)
        np.testing.assert_allclose(mean, [0.8, 0.8, 0.8], atol=1e-4)

    def test_empty_mask_returns_defaults(self):
        """Empty mask → mean=0, std=1 (safe defaults)."""
        img = np.full((32, 32, 3), 0.5, dtype=np.float32)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mean, std = compute_foreground_stats(img, mask=mask)
        np.testing.assert_array_equal(mean, [0, 0, 0])
        np.testing.assert_array_equal(std, [1, 1, 1])


class TestNormalizeColors:
    def test_identity_normalization(self):
        """Same src and ref stats → identity transform."""
        pixels = np.random.rand(100, 3).astype(np.float32)
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.2, 0.2, 0.2], dtype=np.float32)

        result = normalize_colors(pixels, mean, std, mean, std)
        np.testing.assert_allclose(result, np.clip(pixels, 0, 1), atol=1e-5)

    def test_shift_mean(self):
        """Shifting mean from 0.3 to 0.7 with unit std."""
        pixels = np.full((10, 3), 0.3, dtype=np.float32)
        result = normalize_colors(
            pixels,
            src_mean=np.array([0.3, 0.3, 0.3]),
            src_std=np.array([0.1, 0.1, 0.1]),
            ref_mean=np.array([0.7, 0.7, 0.7]),
            ref_std=np.array([0.1, 0.1, 0.1]),
        )
        np.testing.assert_allclose(result, 0.7, atol=1e-5)

    def test_clamping(self):
        """Output is clamped to [0, 1]."""
        pixels = np.array([[0.9, 0.9, 0.9]], dtype=np.float32)
        result = normalize_colors(
            pixels,
            src_mean=np.array([0.5, 0.5, 0.5]),
            src_std=np.array([0.1, 0.1, 0.1]),
            ref_mean=np.array([0.8, 0.8, 0.8]),
            ref_std=np.array([0.2, 0.2, 0.2]),
        )
        assert result.max() <= 1.0
        assert result.min() >= 0.0

    def test_torch_input(self):
        """Torch tensor input works."""
        import torch

        pixels = torch.rand(50, 3)
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.2, 0.2, 0.2], dtype=np.float32)
        result = normalize_colors(pixels, mean, std, mean, std)
        assert isinstance(result, np.ndarray)
        assert result.shape == (50, 3)
