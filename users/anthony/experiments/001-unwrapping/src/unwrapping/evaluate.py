"""Evaluation using DISK features and LightGlue matching."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from wildlife_tools.data import FeatureDataset


def log_gpu_memory(label: str) -> None:
    """Log current and peak GPU memory usage.

    Args:
        label: Description of the current step for the log line.
    """
    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"[GPU] {label}: {allocated:.1f} MB allocated, {peak:.1f} MB peak")


class ImageListDataset:
    """Simple dataset wrapper for a list of images.

    wildlife_tools extractors expect a dataset that returns (image, label) tuples
    and has .metadata (DataFrame) and .col_label attributes.
    """

    def __init__(self, images: list, labels: list | np.ndarray | None = None):
        """Initialize with a list of PIL images or numpy arrays.

        Args:
            images: List of PIL images or numpy arrays (H, W, 3).
            labels: Identity labels for each image. If None, uses indices.
        """
        self.col_label = "identity"
        if labels is None:
            labels = list(range(len(images)))
        self.metadata = pd.DataFrame({"identity": labels})

        self.images = []
        for img in images:
            if isinstance(img, Image.Image):
                img = np.array(img)
            if isinstance(img, np.ndarray):
                if img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                elif img.max() > 1.0:
                    img = img.astype(np.float32) / 255.0
                else:
                    img = img.astype(np.float32)
                img = torch.from_numpy(img).permute(2, 0, 1)
            self.images.append(img)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], idx


def _load_image_as_tensor(path: str | Path, max_size: int = 1024) -> torch.Tensor:
    """Load an image from disk and return as a float32 (C, H, W) tensor.

    Resizes so the long edge is at most max_size to fit in GPU memory.
    """
    img = Image.open(path).convert("RGB")
    if max_size and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    img = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)


class ImagePathDataset:
    """Lazy-loading dataset that reads images from disk on access.

    Avoids holding all images in RAM simultaneously.
    """

    def __init__(
        self,
        paths: list,
        labels: list | np.ndarray | None = None,
        max_size: int = 1024,
    ):
        self.col_label = "identity"
        self.paths = [Path(p) for p in paths]
        self.max_size = max_size
        if labels is None:
            labels = list(range(len(paths)))
        self.metadata = pd.DataFrame({"identity": labels})

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return _load_image_as_tensor(self.paths[idx], self.max_size), idx


class ReIDEvaluator:
    """Evaluator for re-identification using DISK + LightGlue."""

    def __init__(
        self,
        max_keypoints: int = 512,
        force_keypoints: bool = True,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_keypoints = max_keypoints
        self.force_keypoints = force_keypoints

        self._extractor = None
        self._matcher = None

    @property
    def extractor(self):
        """Lazy load DISK extractor."""
        if self._extractor is None:
            from wildlife_tools.features import DiskExtractor

            self._extractor = DiskExtractor(
                device=self.device,
                max_num_keypoints=self.max_keypoints,
                force_num_keypoints=self.force_keypoints,
            )
        return self._extractor

    @property
    def matcher(self):
        """Lazy load LightGlue matcher."""
        if self._matcher is None:
            from wildlife_tools.similarity import MatchLightGlue

            self._matcher = MatchLightGlue(features="disk", device=self.device)
        return self._matcher

    def extract_features(self, dataset: "ImageListDataset") -> FeatureDataset:
        """Extract DISK features from an ImageListDataset.

        Args:
            dataset: ImageListDataset wrapping images and labels.

        Returns:
            FeatureDataset with extracted features and metadata.
        """
        return self.extractor(dataset)

    def compute_similarity_matrix(
        self,
        query_features: FeatureDataset,
        gallery_features: FeatureDataset,
    ) -> np.ndarray:
        """Compute similarity matrix using LightGlue matching.

        The matcher uses CollectCounts with a single threshold, so
        process_results() returns the grid directly as an ndarray.

        Args:
            query_features: FeatureDataset for query images.
            gallery_features: FeatureDataset for gallery images.

        Returns:
            Similarity matrix of shape (n_queries, n_gallery).
        """
        result = self.matcher(query_features, gallery_features)
        # CollectCounts with one threshold returns the grid directly.
        # With multiple thresholds it returns a dict; take the first.
        if isinstance(result, dict):
            key = list(result.keys())[0]
            return np.array(result[key])
        return np.array(result)

    def compute_map(
        self,
        similarity: np.ndarray,
        query_labels: np.ndarray,
        gallery_labels: np.ndarray,
    ) -> float:
        """Compute mean Average Precision.

        Converts the similarity matrix into ranked gallery label predictions
        per query, then calls mean_average_precision(y_true, y_pred).

        Args:
            similarity: Similarity matrix (n_queries, n_gallery).
            query_labels: Identity labels for query images.
            gallery_labels: Identity labels for gallery images.

        Returns:
            Mean AP value.
        """
        from wildlife_datasets.metrics import mean_average_precision

        y_pred = []
        for i in range(len(query_labels)):
            ranked_idx = np.argsort(similarity[i])[::-1]
            y_pred.append(gallery_labels[ranked_idx].tolist())
        return mean_average_precision(query_labels.tolist(), y_pred)

    def compute_top_k_accuracy(
        self,
        similarity: np.ndarray,
        query_labels: np.ndarray,
        gallery_labels: np.ndarray,
        k: int = 1,
    ) -> float:
        """Compute Top-K accuracy.

        Args:
            similarity: Similarity matrix (n_queries, n_gallery).
            query_labels: Identity labels for query images.
            gallery_labels: Identity labels for gallery images.
            k: Number of top matches to consider.

        Returns:
            Top-K accuracy.
        """
        n_queries = len(query_labels)
        correct = 0

        for i in range(n_queries):
            top_k_idx = np.argsort(similarity[i])[-k:][::-1]
            top_k_labels = gallery_labels[top_k_idx]

            if query_labels[i] in top_k_labels:
                correct += 1

        return correct / n_queries


def evaluate_dataset(
    query_dataset: "ImageListDataset",
    gallery_dataset: "ImageListDataset",
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    max_keypoints: int = 512,
    device: str | None = None,
) -> dict:
    """Evaluate re-ID performance on query/gallery datasets.

    Args:
        query_dataset: ImageListDataset for query images.
        gallery_dataset: ImageListDataset for gallery images.
        query_labels: Identity labels for query images.
        gallery_labels: Identity labels for gallery images.
        max_keypoints: Maximum keypoints per image.
        device: Device for inference.

    Returns:
        Dictionary with evaluation metrics.
    """
    evaluator = ReIDEvaluator(
        max_keypoints=max_keypoints,
        force_keypoints=True,
        device=device,
    )

    print(f"Extracting features for {len(query_dataset)} query images...")
    query_features = evaluator.extract_features(query_dataset)

    print(f"Extracting features for {len(gallery_dataset)} gallery images...")
    gallery_features = evaluator.extract_features(gallery_dataset)

    print("Computing similarity matrix...")
    similarity = evaluator.compute_similarity_matrix(query_features, gallery_features)

    map_score = evaluator.compute_map(similarity, query_labels, gallery_labels)
    top1_acc = evaluator.compute_top_k_accuracy(
        similarity, query_labels, gallery_labels, k=1
    )
    top5_acc = evaluator.compute_top_k_accuracy(
        similarity, query_labels, gallery_labels, k=5
    )

    return {
        "mAP": map_score,
        "top1_accuracy": top1_acc,
        "top5_accuracy": top5_acc,
        "n_queries": len(query_dataset),
        "n_gallery": len(gallery_dataset),
    }


def compare_results(
    baseline_results: dict,
    other_results: dict,
) -> dict:
    """Compare baseline and other results.

    Args:
        baseline_results: Results from baseline images.
        other_results: Results from alternative condition.

    Returns:
        Comparison dictionary.
    """
    return {
        "baseline_mAP": baseline_results["mAP"],
        "other_mAP": other_results["mAP"],
        "mAP_improvement": other_results["mAP"] - baseline_results["mAP"],
        "baseline_top1": baseline_results["top1_accuracy"],
        "other_top1": other_results["top1_accuracy"],
        "top1_improvement": other_results["top1_accuracy"]
        - baseline_results["top1_accuracy"],
    }
