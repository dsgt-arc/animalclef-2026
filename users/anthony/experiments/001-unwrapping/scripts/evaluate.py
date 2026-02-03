#!/usr/bin/env python
"""Evaluate re-identification performance on original and unwrapped images.

Supports three conditions: baseline (original segmented), laplacian-unwrapped,
and LSCM-unwrapped textures. Compares mAP and top-k accuracy across all.

Usage:
    # Run a single condition
    uv run python scripts/evaluate.py evaluate --condition baseline ...
    uv run python scripts/evaluate.py evaluate --condition laplacian ...

    # Merge per-condition JSONs and print comparison
    uv run python scripts/evaluate.py merge --results-dir <dir>
"""

import json
from enum import Enum
from pathlib import Path

import numpy as np
import typer
import yaml
from wildlife_datasets.datasets import SealID, SealIDSegmented

from unwrapping.evaluate import (
    ImagePathDataset,
    ReIDEvaluator,
    compare_results,
    log_gpu_memory,
)

app = typer.Typer()


class Condition(str, Enum):
    baseline = "baseline"
    laplacian = "laplacian"
    lscm = "lscm"
    all = "all"


def get_metadata(
    dataset: SealID,
    indices: list[int] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, list[Path]]:
    """Extract metadata from dataset without loading images.

    Returns:
        Tuple of (image_ids, labels, splits, image_paths).
    """
    if indices is None:
        indices = range(len(dataset))

    image_ids = []
    labels = []
    splits = []
    paths = []

    root = Path(dataset.root)
    for idx in indices:
        row = dataset.df.iloc[idx]
        image_ids.append(row.get("image_id", str(idx)))
        labels.append(row["identity"])
        splits.append(row.get("original_split_reid", "database"))
        paths.append(root / row["path"])

    return image_ids, np.array(labels), np.array(splits), paths


def get_texture_paths(
    texture_dir: Path,
    image_ids: list[str],
) -> list[Path]:
    """Build texture file paths, warning on missing files."""
    paths = []
    for image_id in image_ids:
        tex_path = texture_dir / f"{image_id}.png"
        if not tex_path.exists():
            print(f"Warning: Texture not found for {image_id}")
        paths.append(tex_path)
    return paths


def run_evaluation(
    evaluator: ReIDEvaluator,
    query_paths: list[Path],
    gallery_paths: list[Path],
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    condition_name: str,
    max_size: int = 1024,
) -> dict:
    """Run a single evaluation condition using lazy-loaded images."""
    print(f"\n=== {condition_name} Evaluation ===")
    print(f"Query images: {len(query_paths)}, Gallery images: {len(gallery_paths)}")

    query_dataset = ImagePathDataset(
        query_paths, labels=query_labels.tolist(), max_size=max_size
    )
    gallery_dataset = ImagePathDataset(
        gallery_paths, labels=gallery_labels.tolist(), max_size=max_size
    )

    print("Extracting query features...")
    query_features = evaluator.extract_features(query_dataset)
    log_gpu_memory("After query feature extraction")

    print("Extracting gallery features...")
    gallery_features = evaluator.extract_features(gallery_dataset)
    log_gpu_memory("After gallery feature extraction")

    print("Computing similarity matrix...")
    similarity = evaluator.compute_similarity_matrix(query_features, gallery_features)
    log_gpu_memory("After similarity computation")

    map_score = evaluator.compute_map(similarity, query_labels, gallery_labels)
    top1_acc = evaluator.compute_top_k_accuracy(
        similarity, query_labels, gallery_labels, k=1
    )
    top5_acc = evaluator.compute_top_k_accuracy(
        similarity, query_labels, gallery_labels, k=5
    )

    result = {
        "mAP": float(map_score),
        "top1_accuracy": float(top1_acc),
        "top5_accuracy": float(top5_acc),
        "n_queries": len(query_paths),
        "n_gallery": len(gallery_paths),
    }

    print(f"\n{condition_name} Results:")
    print(f"  mAP: {map_score:.4f} ({map_score * 100:.2f}%)")
    print(f"  Top-1 Accuracy: {top1_acc:.4f} ({top1_acc * 100:.2f}%)")
    print(f"  Top-5 Accuracy: {top5_acc:.4f} ({top5_acc * 100:.2f}%)")

    return result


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
    segmented_root: Path | None = typer.Option(
        None,
        help="Override SealIDSegmented root path",
    ),
    texture_dir_laplacian: Path | None = typer.Option(
        None,
        help="Laplacian texture directory (overrides config)",
    ),
    texture_dir_lscm: Path | None = typer.Option(
        None,
        help="LSCM texture directory (overrides config)",
    ),
    results_dir: Path | None = typer.Option(
        None,
        help="Override results directory",
    ),
    condition: Condition = typer.Option(
        Condition.all,
        help="Which condition to evaluate: baseline, laplacian, lscm, or all",
    ),
    limit: int = typer.Option(
        0,
        help="Limit number of images (0 = all)",
    ),
):
    """Evaluate re-ID performance across baseline, laplacian, and LSCM conditions."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset_root = Path(data_root or config["dataset"]["root"]).expanduser()
    seg_root = Path(segmented_root or config["dataset"]["segmented_root"]).expanduser()
    res_path = Path(results_dir or config["artifacts"]["results"]).expanduser()
    res_path.mkdir(parents=True, exist_ok=True)

    laplacian_dir = Path(
        texture_dir_laplacian or config["laplacian"]["output_dir"]
    ).expanduser()
    lscm_dir = Path(texture_dir_lscm or config["lscm"]["output_dir"]).expanduser()

    eval_config = config["evaluate"]

    print(f"Dataset root: {dataset_root}")
    print(f"Segmented root: {seg_root}")
    print(f"Laplacian textures: {laplacian_dir}")
    print(f"LSCM textures: {lscm_dir}")
    print(f"Results directory: {res_path}")
    print(f"Condition: {condition.value}")

    conditions_to_run = (
        [Condition.baseline, Condition.laplacian, Condition.lscm]
        if condition == Condition.all
        else [condition]
    )

    # Load SealID metadata (for image_ids and splits)
    print("Loading SealID dataset metadata...")
    dataset = SealID(str(dataset_root), img_load="full")

    indices = list(range(len(dataset)))
    if limit > 0:
        indices = indices[:limit]

    print("Reading metadata...")
    image_ids, labels, splits, image_paths = get_metadata(dataset, indices)

    query_mask = splits == "query"
    gallery_mask = splits == "database"

    query_labels = labels[query_mask]
    gallery_labels = labels[gallery_mask]

    query_image_ids = [image_ids[i] for i in range(len(image_ids)) if query_mask[i]]
    gallery_image_ids = [image_ids[i] for i in range(len(image_ids)) if gallery_mask[i]]

    print(f"Total images: {len(image_ids)}")
    print(f"Query: {query_mask.sum()}, Database: {gallery_mask.sum()}")

    if query_mask.sum() == 0 or gallery_mask.sum() == 0:
        print("ERROR: No query or database images found. Check split column values.")
        print(f"Unique split values: {np.unique(splits)}")
        raise typer.Exit(1)

    # For baseline, load segmented dataset paths
    if Condition.baseline in conditions_to_run:
        print("Loading SealIDSegmented dataset for baseline...")
        seg_dataset = SealIDSegmented(str(seg_root), img_load="full")
        seg_indices = list(range(len(seg_dataset)))
        if limit > 0:
            seg_indices = seg_indices[:limit]
        _, _, _, seg_image_paths = get_metadata(seg_dataset, seg_indices)

        seg_query_paths = [
            seg_image_paths[i] for i in range(len(seg_image_paths)) if query_mask[i]
        ]
        seg_gallery_paths = [
            seg_image_paths[i] for i in range(len(seg_image_paths)) if gallery_mask[i]
        ]

    # Shared evaluator
    evaluator = ReIDEvaluator(
        max_keypoints=eval_config["max_keypoints"],
        force_keypoints=eval_config["force_keypoints"],
    )

    results = {}

    for cond in conditions_to_run:
        if cond == Condition.baseline:
            results["baseline"] = run_evaluation(
                evaluator,
                seg_query_paths,
                seg_gallery_paths,
                query_labels,
                gallery_labels,
                "Baseline (Segmented)",
                max_size=512,
            )

        elif cond == Condition.laplacian:
            if laplacian_dir.exists():
                print("\nLoading Laplacian texture paths...")
                query_tex = get_texture_paths(laplacian_dir, query_image_ids)
                gallery_tex = get_texture_paths(laplacian_dir, gallery_image_ids)
                results["laplacian"] = run_evaluation(
                    evaluator,
                    query_tex,
                    gallery_tex,
                    query_labels,
                    gallery_labels,
                    "Laplacian",
                )
            else:
                print(f"\nSkipping Laplacian: directory not found ({laplacian_dir})")

        elif cond == Condition.lscm:
            if lscm_dir.exists():
                print("\nLoading LSCM texture paths...")
                query_tex = get_texture_paths(lscm_dir, query_image_ids)
                gallery_tex = get_texture_paths(lscm_dir, gallery_image_ids)
                results["lscm"] = run_evaluation(
                    evaluator,
                    query_tex,
                    gallery_tex,
                    query_labels,
                    gallery_labels,
                    "LSCM",
                )
            else:
                print(f"\nSkipping LSCM: directory not found ({lscm_dir})")

    # Save per-condition results
    if condition == Condition.all:
        # Running all: save combined file and do comparisons inline
        if "baseline" in results:
            for cond_name in ["laplacian", "lscm"]:
                if cond_name in results:
                    comparison = compare_results(
                        results["baseline"], results[cond_name]
                    )
                    results[f"comparison_baseline_vs_{cond_name}"] = comparison
                    print(f"\n=== Baseline vs {cond_name.title()} ===")
                    print(
                        f"  mAP: {comparison['baseline_mAP'] * 100:.2f}% -> "
                        f"{comparison['other_mAP'] * 100:.2f}% "
                        f"({comparison['mAP_improvement'] * 100:+.2f}%)"
                    )
                    print(
                        f"  Top-1: {comparison['baseline_top1'] * 100:.2f}% -> "
                        f"{comparison['other_top1'] * 100:.2f}% "
                        f"({comparison['top1_improvement'] * 100:+.2f}%)"
                    )

            print("\n=== Paper Targets ===")
            print(
                f"  Expected baseline mAP: ~12.7%, Got: "
                f"{results['baseline']['mAP'] * 100:.1f}%"
            )

        _save_and_print(results, res_path / "evaluation_results.json")
    else:
        # Single condition: save per-condition file
        output_file = res_path / f"evaluation_{condition.value}.json"
        _save_and_print(results, output_file)


@app.command()
def merge(
    results_dir: Path = typer.Option(
        ...,
        help="Directory containing per-condition evaluation_*.json files",
    ),
):
    """Merge per-condition evaluation JSONs, compare results, and print summary."""
    results_dir = results_dir.expanduser()
    results = {}

    for cond in ["baseline", "laplacian", "lscm"]:
        cond_file = results_dir / f"evaluation_{cond}.json"
        if cond_file.exists():
            with open(cond_file) as f:
                data = json.load(f)
            # Per-condition files store {condition_name: metrics}
            if cond in data:
                results[cond] = data[cond]
            else:
                # Fallback: file may be flat metrics dict
                results[cond] = data
            print(f"Loaded {cond} results from {cond_file}")
        else:
            print(f"Skipping {cond}: {cond_file} not found")

    if not results:
        print("ERROR: No per-condition results found.")
        raise typer.Exit(1)

    # Comparisons
    if "baseline" in results:
        for cond_name in ["laplacian", "lscm"]:
            if cond_name in results:
                comparison = compare_results(results["baseline"], results[cond_name])
                results[f"comparison_baseline_vs_{cond_name}"] = comparison
                print(f"\n=== Baseline vs {cond_name.title()} ===")
                print(
                    f"  mAP: {comparison['baseline_mAP'] * 100:.2f}% -> "
                    f"{comparison['other_mAP'] * 100:.2f}% "
                    f"({comparison['mAP_improvement'] * 100:+.2f}%)"
                )
                print(
                    f"  Top-1: {comparison['baseline_top1'] * 100:.2f}% -> "
                    f"{comparison['other_top1'] * 100:.2f}% "
                    f"({comparison['top1_improvement'] * 100:+.2f}%)"
                )

        print("\n=== Paper Targets ===")
        print(
            f"  Expected baseline mAP: ~12.7%, Got: "
            f"{results['baseline']['mAP'] * 100:.1f}%"
        )

    output_file = results_dir / "evaluation_results.json"
    _save_and_print(results, output_file)


def _save_and_print(results: dict, output_file: Path):
    """Save results to JSON and print summary."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")

    # Print summary table
    conditions = [k for k in results if not k.startswith("comparison")]
    if conditions:
        print("\n=== Summary ===")
        print(f"{'Condition':<15} {'mAP':>8} {'Top-1':>8} {'Top-5':>8}")
        print("-" * 42)
        for cond in conditions:
            r = results[cond]
            print(
                f"{cond:<15} {r['mAP'] * 100:>7.2f}% "
                f"{r['top1_accuracy'] * 100:>7.2f}% "
                f"{r['top5_accuracy'] * 100:>7.2f}%"
            )


if __name__ == "__main__":
    app()
