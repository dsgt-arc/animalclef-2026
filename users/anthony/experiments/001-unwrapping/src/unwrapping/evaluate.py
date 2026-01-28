"""Evaluation using DISK features and LightGlue matching."""

import numpy as np
import pandas as pd
import torch
from PIL import Image


class ImageListDataset:
    """Simple dataset wrapper for a list of images.

    wildlife_tools extractors expect a dataset that returns (image, label) tuples.
    The image should be a tensor in CHW format for the DataLoader to collate.
    """

    def __init__(self, images: list):
        """Initialize with a list of PIL images or numpy arrays."""
        self.images = []
        self.col_label = "label"  # Required by wildlife_tools
        # Create metadata DataFrame with one entry per image
        self.metadata = pd.DataFrame({"label": list(range(len(images)))})
        for img in images:
            if isinstance(img, Image.Image):
                img = np.array(img)
            if isinstance(img, np.ndarray):
                # Normalize to [0, 1] float
                if img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                elif img.max() > 1.0:
                    img = img.astype(np.float32) / 255.0
                else:
                    img = img.astype(np.float32)
                # Convert HWC to CHW and to tensor
                img = torch.from_numpy(img).permute(2, 0, 1)
            self.images.append(img)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Return (image, label) tuple - label is just the index
        return self.images[idx], idx


class ReIDEvaluator:
    """Evaluator for re-identification using DISK + LightGlue."""

    def __init__(
        self,
        max_keypoints: int = 512,
        force_keypoints: bool = True,
        device: str | None = None,
    ):
        """Initialize evaluator.

        Args:
            max_keypoints: Maximum number of keypoints to extract
            force_keypoints: Force extraction of exact number of keypoints
            device: Device for inference
        """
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

    def extract_features(self, images: list[np.ndarray]) -> list[dict]:
        """Extract DISK features from images.

        Args:
            images: List of images as numpy arrays (H, W, 3)

        Returns:
            List of feature dictionaries
        """
        # Wrap images in a dataset-like object for wildlife_tools
        dataset = ImageListDataset(images)
        feature_dataset = self.extractor(dataset)
        # FeatureDataset returns (feature_dict, label) tuples, extract just the dicts
        features = [feat for feat, _ in feature_dataset]
        return features

    def compute_similarity_matrix(
        self,
        query_features: list[dict],
        gallery_features: list[dict],
    ) -> np.ndarray:
        """Compute similarity matrix using LightGlue matching.

        Args:
            query_features: Features for query images
            gallery_features: Features for gallery images

        Returns:
            Similarity matrix of shape (n_queries, n_gallery)
        """
        similarity = self.matcher(query_features, gallery_features)
        return similarity

    def compute_map(
        self,
        similarity: np.ndarray,
        query_labels: np.ndarray,
        gallery_labels: np.ndarray,
    ) -> float:
        """Compute mean Average Precision.

        Args:
            similarity: Similarity matrix (n_queries, n_gallery)
            query_labels: Identity labels for query images
            gallery_labels: Identity labels for gallery images

        Returns:
            Mean AP value
        """
        from wildlife_datasets.metrics import mean_average_precision

        return mean_average_precision(similarity, query_labels, gallery_labels)

    def compute_top_k_accuracy(
        self,
        similarity: np.ndarray,
        query_labels: np.ndarray,
        gallery_labels: np.ndarray,
        k: int = 1,
    ) -> float:
        """Compute Top-K accuracy.

        Args:
            similarity: Similarity matrix (n_queries, n_gallery)
            query_labels: Identity labels for query images
            gallery_labels: Identity labels for gallery images
            k: Number of top matches to consider

        Returns:
            Top-K accuracy
        """
        n_queries = len(query_labels)
        correct = 0

        for i in range(n_queries):
            # Get top-k indices by similarity
            top_k_idx = np.argsort(similarity[i])[-k:][::-1]
            top_k_labels = gallery_labels[top_k_idx]

            if query_labels[i] in top_k_labels:
                correct += 1

        return correct / n_queries


def evaluate_dataset(
    images: list[np.ndarray],
    labels: np.ndarray,
    splits: np.ndarray,
    max_keypoints: int = 512,
    device: str | None = None,
) -> dict:
    """Evaluate re-ID performance on a dataset.

    Args:
        images: List of images
        labels: Identity labels for each image
        splits: Split assignments ('query' or 'gallery') for each image
        max_keypoints: Maximum keypoints per image
        device: Device for inference

    Returns:
        Dictionary with evaluation metrics
    """
    evaluator = ReIDEvaluator(
        max_keypoints=max_keypoints,
        force_keypoints=True,
        device=device,
    )

    # Separate query and gallery
    query_mask = splits == "query"
    gallery_mask = splits == "gallery"

    query_images = [images[i] for i in range(len(images)) if query_mask[i]]
    gallery_images = [images[i] for i in range(len(images)) if gallery_mask[i]]
    query_labels = labels[query_mask]
    gallery_labels = labels[gallery_mask]

    # Extract features
    print(f"Extracting features for {len(query_images)} query images...")
    query_features = evaluator.extract_features(query_images)

    print(f"Extracting features for {len(gallery_images)} gallery images...")
    gallery_features = evaluator.extract_features(gallery_images)

    # Compute similarity
    print("Computing similarity matrix...")
    similarity = evaluator.compute_similarity_matrix(query_features, gallery_features)

    # Compute metrics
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
        "n_queries": len(query_images),
        "n_gallery": len(gallery_images),
    }


def compare_results(
    baseline_results: dict,
    unwrapped_results: dict,
) -> dict:
    """Compare baseline and unwrapped results.

    Args:
        baseline_results: Results from original images
        unwrapped_results: Results from unwrapped textures

    Returns:
        Comparison dictionary
    """
    return {
        "baseline_mAP": baseline_results["mAP"],
        "unwrapped_mAP": unwrapped_results["mAP"],
        "mAP_improvement": unwrapped_results["mAP"] - baseline_results["mAP"],
        "baseline_top1": baseline_results["top1_accuracy"],
        "unwrapped_top1": unwrapped_results["top1_accuracy"],
        "top1_improvement": unwrapped_results["top1_accuracy"]
        - baseline_results["top1_accuracy"],
    }
