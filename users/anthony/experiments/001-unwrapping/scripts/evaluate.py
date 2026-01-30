#!/usr/bin/env python
"""Evaluate re-identification performance on original and unwrapped images."""

import json
from pathlib import Path

import numpy as np
import typer
import yaml
from PIL import Image
from tqdm import tqdm
from wildlife_datasets.datasets import SealID

from unwrapping.evaluate import ReIDEvaluator, compare_results

app = typer.Typer()


def load_images_from_dataset(
    dataset: SealID,
    indices: list[int] | None = None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Load images, labels, and splits from dataset.

    Args:
        dataset: SealID dataset instance
        indices: Optional subset of indices to load

    Returns:
        Tuple of (images, labels, splits)
    """
    if indices is None:
        indices = range(len(dataset))

    images = []
    labels = []
    splits = []

    for idx in tqdm(indices, desc="Loading images"):
        img, _ = dataset[idx]
        if isinstance(img, Image.Image):
            img = np.array(img)
        images.append(img)

        row = dataset.df.iloc[idx]
        labels.append(row["identity"])
        splits.append(row.get("original_split_reid", "gallery"))

    return images, np.array(labels), np.array(splits)


def load_textures(
    texture_dir: Path,
    dataset: SealID,
    indices: list[int] | None = None,
) -> list[np.ndarray]:
    """Load unwrapped textures.

    Args:
        texture_dir: Directory containing texture images
        dataset: SealID dataset for image IDs
        indices: Optional subset of indices

    Returns:
        List of texture images
    """
    if indices is None:
        indices = range(len(dataset))

    textures = []

    for idx in tqdm(indices, desc="Loading textures"):
        row = dataset.df.iloc[idx]
        image_id = row.get("image_id", str(idx))

        tex_path = texture_dir / f"{image_id}.png"
        if tex_path.exists():
            tex = np.array(Image.open(tex_path).convert("RGB"))
        else:
            # Fallback to black image if texture missing
            tex = np.zeros((512, 512, 3), dtype=np.uint8)
            print(f"Warning: Texture not found for {image_id}")

        textures.append(tex)

    return textures


@app.command()
def evaluate(
    config_path: Path = typer.Option(
        Path(__file__).parent.parent / "config.yaml",
        help="Path to config file",
    ),
    data_root: Path | None = typer.Option(
        None,
        help="Override dataset root path",
    ),
    texture_dir: Path | None = typer.Option(
        None,
        help="Override texture directory",
    ),
    results_dir: Path | None = typer.Option(
        None,
        help="Override results directory",
    ),
    baseline_only: bool = typer.Option(
        False,
        help="Only run baseline evaluation (original images)",
    ),
    unwrapped_only: bool = typer.Option(
        False,
        help="Only run unwrapped evaluation",
    ),
    limit: int | None = typer.Option(
        None,
        help="Limit number of images",
    ),
):
    """Evaluate re-ID performance and compare baseline vs unwrapped."""
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Resolve paths
    dataset_root = Path(data_root or config["dataset"]["root"]).expanduser()
    tex_path = Path(texture_dir or config["unwrap"]["output_dir"]).expanduser()
    res_path = Path(results_dir or config["artifacts"]["results"]).expanduser()
    res_path.mkdir(parents=True, exist_ok=True)

    eval_config = config["evaluate"]

    print(f"Dataset root: {dataset_root}")
    print(f"Texture directory: {tex_path}")
    print(f"Results directory: {res_path}")

    # Load dataset
    print("Loading SealID dataset...")
    dataset = SealID(str(dataset_root), img_load="full_mask")

    # Determine indices
    indices = list(range(len(dataset)))
    if limit:
        indices = indices[:limit]

    # Initialize evaluator
    evaluator = ReIDEvaluator(
        max_keypoints=eval_config["max_keypoints"],
        force_keypoints=eval_config["force_keypoints"],
    )

    results = {}

    # Baseline evaluation
    if not unwrapped_only:
        print("\n=== Baseline Evaluation (Original Images) ===")
        images, labels, splits = load_images_from_dataset(dataset, indices)

        # Separate query and gallery
        query_mask = splits == "query"
        gallery_mask = splits == "gallery"

        query_images = [images[i] for i in range(len(images)) if query_mask[i]]
        gallery_images = [images[i] for i in range(len(images)) if gallery_mask[i]]
        query_labels = labels[query_mask]
        gallery_labels = labels[gallery_mask]

        print(f"Query images: {len(query_images)}")
        print(f"Gallery images: {len(gallery_images)}")

        # Extract features
        print("Extracting query features...")
        query_features = evaluator.extract_features(query_images)

        print("Extracting gallery features...")
        gallery_features = evaluator.extract_features(gallery_images)

        # Compute similarity
        print("Computing similarity matrix...")
        similarity = evaluator.compute_similarity_matrix(
            query_features, gallery_features
        )

        # Compute metrics
        baseline_map = evaluator.compute_map(similarity, query_labels, gallery_labels)
        baseline_top1 = evaluator.compute_top_k_accuracy(
            similarity, query_labels, gallery_labels, k=1
        )
        baseline_top5 = evaluator.compute_top_k_accuracy(
            similarity, query_labels, gallery_labels, k=5
        )

        results["baseline"] = {
            "mAP": float(baseline_map),
            "top1_accuracy": float(baseline_top1),
            "top5_accuracy": float(baseline_top5),
            "n_queries": len(query_images),
            "n_gallery": len(gallery_images),
        }

        print("\nBaseline Results:")
        print(f"  mAP: {baseline_map:.4f} ({baseline_map * 100:.2f}%)")
        print(f"  Top-1 Accuracy: {baseline_top1:.4f} ({baseline_top1 * 100:.2f}%)")
        print(f"  Top-5 Accuracy: {baseline_top5:.4f} ({baseline_top5 * 100:.2f}%)")

    # Unwrapped evaluation
    if not baseline_only:
        print("\n=== Unwrapped Evaluation ===")

        # Need to reload splits if we skipped baseline
        if unwrapped_only:
            _, labels, splits = load_images_from_dataset(dataset, indices)
            query_mask = splits == "query"
            gallery_mask = splits == "gallery"
            query_labels = labels[query_mask]
            gallery_labels = labels[gallery_mask]

        # Load textures
        textures = load_textures(tex_path, dataset, indices)

        query_textures = [textures[i] for i in range(len(textures)) if query_mask[i]]
        gallery_textures = [
            textures[i] for i in range(len(textures)) if gallery_mask[i]
        ]

        print(f"Query textures: {len(query_textures)}")
        print(f"Gallery textures: {len(gallery_textures)}")

        # Extract features
        print("Extracting query features...")
        query_features = evaluator.extract_features(query_textures)

        print("Extracting gallery features...")
        gallery_features = evaluator.extract_features(gallery_textures)

        # Compute similarity
        print("Computing similarity matrix...")
        similarity = evaluator.compute_similarity_matrix(
            query_features, gallery_features
        )

        # Compute metrics
        unwrapped_map = evaluator.compute_map(similarity, query_labels, gallery_labels)
        unwrapped_top1 = evaluator.compute_top_k_accuracy(
            similarity, query_labels, gallery_labels, k=1
        )
        unwrapped_top5 = evaluator.compute_top_k_accuracy(
            similarity, query_labels, gallery_labels, k=5
        )

        results["unwrapped"] = {
            "mAP": float(unwrapped_map),
            "top1_accuracy": float(unwrapped_top1),
            "top5_accuracy": float(unwrapped_top5),
            "n_queries": len(query_textures),
            "n_gallery": len(gallery_textures),
        }

        print("\nUnwrapped Results:")
        print(f"  mAP: {unwrapped_map:.4f} ({unwrapped_map * 100:.2f}%)")
        print(f"  Top-1 Accuracy: {unwrapped_top1:.4f} ({unwrapped_top1 * 100:.2f}%)")
        print(f"  Top-5 Accuracy: {unwrapped_top5:.4f} ({unwrapped_top5 * 100:.2f}%)")

    # Compare results
    if "baseline" in results and "unwrapped" in results:
        comparison = compare_results(results["baseline"], results["unwrapped"])
        results["comparison"] = comparison

        print("\n=== Comparison ===")
        print(
            f"  mAP Improvement: {comparison['mAP_improvement']:.4f} ({comparison['mAP_improvement'] * 100:.2f}%)"
        )
        print(
            f"  Top-1 Improvement: {comparison['top1_improvement']:.4f} ({comparison['top1_improvement'] * 100:.2f}%)"
        )

        # Compare to paper targets
        print("\n=== Paper Targets ===")
        print(
            f"  Expected baseline mAP: ~12.7%, Got: {results['baseline']['mAP'] * 100:.1f}%"
        )
        print(
            f"  Expected unwrapped mAP: ~15.4%, Got: {results['unwrapped']['mAP'] * 100:.1f}%"
        )
        print(
            f"  Expected improvement: ~2.7%, Got: {comparison['mAP_improvement'] * 100:.1f}%"
        )

    # Save results
    results_file = res_path / "evaluation_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    app()
