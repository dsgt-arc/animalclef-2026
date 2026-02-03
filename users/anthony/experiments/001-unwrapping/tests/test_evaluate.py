"""Tests for evaluation module."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


class TestImageListDataset:
    """Tests for ImageListDataset."""

    def test_with_labels(self):
        """Test dataset creation with identity labels."""
        from unwrapping.evaluate import ImageListDataset

        images = [
            np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(3)
        ]
        labels = ["seal_a", "seal_b", "seal_a"]
        dataset = ImageListDataset(images, labels=labels)

        assert len(dataset) == 3
        assert dataset.col_label == "identity"
        assert list(dataset.metadata["identity"]) == ["seal_a", "seal_b", "seal_a"]

        img, label = dataset[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape[0] == 3  # CHW

    def test_without_labels(self):
        """Test dataset creation with default index labels."""
        from unwrapping.evaluate import ImageListDataset

        images = [
            np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)
        ]
        dataset = ImageListDataset(images)

        assert list(dataset.metadata["identity"]) == [0, 1]


class TestImagePathDataset:
    """Tests for ImagePathDataset."""

    def test_lazy_loading(self, tmp_path):
        """Test that images are loaded lazily from disk."""
        from unwrapping.evaluate import ImagePathDataset

        # Write temp images
        paths = []
        for i in range(3):
            img = Image.fromarray(
                np.random.randint(0, 255, (100, 80, 3), dtype=np.uint8)
            )
            p = tmp_path / f"img_{i}.png"
            img.save(p)
            paths.append(p)

        dataset = ImagePathDataset(paths, labels=["a", "b", "c"])

        assert len(dataset) == 3
        assert dataset.col_label == "identity"
        assert list(dataset.metadata["identity"]) == ["a", "b", "c"]

        tensor, idx = dataset[0]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape[0] == 3  # CHW
        assert idx == 0

    def test_max_size_resize(self, tmp_path):
        """Test that images are resized when exceeding max_size."""
        from unwrapping.evaluate import ImagePathDataset

        # Create a large image (800x600)
        img = Image.fromarray(np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8))
        p = tmp_path / "large.png"
        img.save(p)

        dataset = ImagePathDataset([p], max_size=512)
        tensor, _ = dataset[0]

        # Long edge should be at most 512
        assert max(tensor.shape[1], tensor.shape[2]) <= 512

    def test_small_image_not_resized(self, tmp_path):
        """Test that images smaller than max_size are not resized."""
        from unwrapping.evaluate import ImagePathDataset

        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        p = tmp_path / "small.png"
        img.save(p)

        dataset = ImagePathDataset([p], max_size=512)
        tensor, _ = dataset[0]

        assert tensor.shape[1] == 64
        assert tensor.shape[2] == 64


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


class TestComputeMap:
    """Tests for mAP computation."""

    def test_perfect_map(self):
        """Perfect ranking should give mAP = 1.0."""
        from unwrapping.evaluate import ReIDEvaluator

        evaluator = ReIDEvaluator(device="cpu")

        similarity = np.array(
            [
                [0.9, 0.1, 0.2],
                [0.1, 0.8, 0.3],
                [0.2, 0.3, 0.7],
            ]
        )
        query_labels = np.array(["a", "b", "c"])
        gallery_labels = np.array(["a", "b", "c"])

        map_score = evaluator.compute_map(similarity, query_labels, gallery_labels)
        assert map_score == 1.0

    def test_imperfect_map(self):
        """Imperfect ranking should give mAP < 1.0."""
        from unwrapping.evaluate import ReIDEvaluator

        evaluator = ReIDEvaluator(device="cpu")

        # Query 1's best match is gallery 2 (wrong)
        similarity = np.array(
            [
                [0.9, 0.1, 0.2],
                [0.1, 0.3, 0.8],
                [0.2, 0.3, 0.7],
            ]
        )
        query_labels = np.array(["a", "b", "c"])
        gallery_labels = np.array(["a", "b", "c"])

        map_score = evaluator.compute_map(similarity, query_labels, gallery_labels)
        assert 0.0 < map_score < 1.0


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
        assert comparison["baseline_mAP"] == 0.127
        assert comparison["other_mAP"] == 0.154

        assert "top1_improvement" in comparison
        assert abs(comparison["top1_improvement"] - 0.054) < 0.001


class TestMerge:
    """Tests for the merge logic."""

    def test_merge_combines_conditions(self, tmp_path):
        """Test that merge reads per-condition JSONs and produces combined output."""
        from typer.testing import CliRunner

        # Import here to avoid import errors at collection time
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

        # Write per-condition JSON files
        baseline_data = {
            "baseline": {
                "mAP": 0.127,
                "top1_accuracy": 0.45,
                "top5_accuracy": 0.70,
                "n_queries": 50,
                "n_gallery": 100,
            }
        }
        laplacian_data = {
            "laplacian": {
                "mAP": 0.154,
                "top1_accuracy": 0.50,
                "top5_accuracy": 0.75,
                "n_queries": 50,
                "n_gallery": 100,
            }
        }

        (tmp_path / "evaluation_baseline.json").write_text(json.dumps(baseline_data))
        (tmp_path / "evaluation_laplacian.json").write_text(json.dumps(laplacian_data))

        # Import the app and run merge via CLI runner
        from scripts.evaluate import app

        runner = CliRunner()
        result = runner.invoke(app, ["merge", "--results-dir", str(tmp_path)])
        assert result.exit_code == 0

        # Check merged output
        merged_file = tmp_path / "evaluation_results.json"
        assert merged_file.exists()

        merged = json.loads(merged_file.read_text())
        assert "baseline" in merged
        assert "laplacian" in merged
        assert "comparison_baseline_vs_laplacian" in merged
        assert merged["comparison_baseline_vs_laplacian"][
            "mAP_improvement"
        ] == pytest.approx(0.027, abs=0.001)


class TestLogGpuMemory:
    """Tests for GPU memory logging helper."""

    def test_no_crash_without_cuda(self):
        """log_gpu_memory should not crash when CUDA is unavailable."""
        from unwrapping.evaluate import log_gpu_memory

        # Should silently return on CPU-only systems
        log_gpu_memory("test step")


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
        from unwrapping.evaluate import ImageListDataset, ReIDEvaluator

        evaluator = ReIDEvaluator(max_keypoints=64, device="cuda")

        # Create synthetic images with some texture
        images = []
        for i in range(3):
            img = np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8)
            # Add some patterns
            img[20:40, 20:40] = [255, 0, 0]
            img[60:80, 60:80] = [0, 255, 0]
            images.append(img)

        dataset = ImageListDataset(images, labels=["a", "b", "c"])
        features = evaluator.extract_features(dataset)

        assert len(features) == 3
        # FeatureDataset returns (feature_dict, label) tuples
        for feat, label in features:
            assert isinstance(feat, dict)
