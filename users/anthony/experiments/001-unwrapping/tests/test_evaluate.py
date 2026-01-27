"""Tests for evaluation module."""

import numpy as np
import pytest
import torch


class TestReIDEvaluator:
    """Tests for ReIDEvaluator class."""

    def test_import(self):
        """Test module import."""
        from unwrapping.evaluate import ReIDEvaluator

        assert ReIDEvaluator is not None

    def test_initialization(self):
        """Test evaluator initialization without loading models."""
        from unwrapping.evaluate import ReIDEvaluator

        evaluator = ReIDEvaluator(max_keypoints=512, device="cpu")

        assert evaluator.max_keypoints == 512
        assert evaluator.force_keypoints is True
        # Models should not be loaded yet (lazy loading)
        assert evaluator._extractor is None
        assert evaluator._matcher is None

    def test_compute_top_k_accuracy(self):
        """Test top-k accuracy computation."""
        from unwrapping.evaluate import ReIDEvaluator

        evaluator = ReIDEvaluator(device="cpu")

        # Create mock similarity matrix
        # Higher similarity = better match
        similarity = np.array(
            [
                [0.9, 0.1, 0.2],  # Query 0: best match is gallery 0
                [0.1, 0.8, 0.3],  # Query 1: best match is gallery 1
                [0.2, 0.3, 0.7],  # Query 2: best match is gallery 2
            ]
        )

        query_labels = np.array([0, 1, 2])
        gallery_labels = np.array([0, 1, 2])

        # Perfect matching
        top1 = evaluator.compute_top_k_accuracy(
            similarity, query_labels, gallery_labels, k=1
        )
        assert top1 == 1.0

        # With some mismatches
        similarity_noisy = np.array(
            [
                [0.9, 0.1, 0.2],  # Correct: gallery 0
                [0.1, 0.3, 0.8],  # Wrong top-1: gallery 2, correct is 1
                [0.2, 0.3, 0.7],  # Correct: gallery 2
            ]
        )

        top1_noisy = evaluator.compute_top_k_accuracy(
            similarity_noisy, query_labels, gallery_labels, k=1
        )
        assert top1_noisy == 2 / 3  # 2 correct out of 3

        top2_noisy = evaluator.compute_top_k_accuracy(
            similarity_noisy, query_labels, gallery_labels, k=2
        )
        assert top2_noisy == 1.0  # All correct within top-2


class TestCompareResults:
    """Tests for result comparison."""

    def test_import(self):
        """Test function import."""
        from unwrapping.evaluate import compare_results

        assert compare_results is not None

    def test_comparison(self):
        """Test result comparison."""
        from unwrapping.evaluate import compare_results

        baseline = {
            "mAP": 0.127,
            "top1_accuracy": 0.45,
        }

        unwrapped = {
            "mAP": 0.154,
            "top1_accuracy": 0.504,
        }

        comparison = compare_results(baseline, unwrapped)

        assert "mAP_improvement" in comparison
        assert abs(comparison["mAP_improvement"] - 0.027) < 0.001

        assert "top1_improvement" in comparison
        assert abs(comparison["top1_improvement"] - 0.054) < 0.001


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
class TestReIDEvaluatorGPU:
    """GPU-dependent tests for ReIDEvaluator."""

    def test_extractor_loading(self):
        """Test DISK extractor can be loaded."""
        from unwrapping.evaluate import ReIDEvaluator

        evaluator = ReIDEvaluator(max_keypoints=128, device="cuda")

        # Access extractor to trigger loading
        extractor = evaluator.extractor

        assert extractor is not None

    def test_matcher_loading(self):
        """Test LightGlue matcher can be loaded."""
        from unwrapping.evaluate import ReIDEvaluator

        evaluator = ReIDEvaluator(device="cuda")

        # Access matcher to trigger loading
        matcher = evaluator.matcher

        assert matcher is not None

    def test_feature_extraction(self):
        """Test feature extraction on synthetic images."""
        from unwrapping.evaluate import ReIDEvaluator

        evaluator = ReIDEvaluator(max_keypoints=64, device="cuda")

        # Create synthetic images with some texture
        images = []
        for i in range(3):
            img = np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8)
            # Add some patterns
            img[20:40, 20:40] = [255, 0, 0]
            img[60:80, 60:80] = [0, 255, 0]
            images.append(img)

        features = evaluator.extract_features(images)

        assert len(features) == 3
        # Each feature dict should have keypoints and descriptors
        for feat in features:
            assert isinstance(feat, dict)
