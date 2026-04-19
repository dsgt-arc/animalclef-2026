#!/usr/bin/env python3
"""Evaluate the best dual-global lynx similarity with a mutual-kNN graph backend."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold

from lynx_pipeline.embeddings import compute_embedding_similarity
from run_lynx_dual_embedding_calibrated import (
    apply_calibration,
    build_cfg,
    extract_model_embeddings,
    fit_calibrator,
    load_lynx_train,
    load_masks,
    retrieval_metrics_from_similarity,
)


DEFAULT_K_GRID = (5, 8, 10, 12, 15, 20, 25, 30)
DEFAULT_TAU_GRID = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--metadata", type=str, default="metadata.csv")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--primary-model", type=str, default="miewid-msv3")
    parser.add_argument("--secondary-model", type=str, default="megadescriptor-l-384")
    parser.add_argument("--emb-crop-mode", type=str, default="torso", choices=["none", "torso"])
    parser.add_argument("--no-emb-mask-background", action="store_true")
    parser.add_argument("--primary-weight", type=float, default=0.6)
    parser.add_argument("--secondary-weight", type=float, default=0.4)
    parser.add_argument("--calibration-method", type=str, default="isotonic", choices=["isotonic", "beta", "none"])
    parser.add_argument("--erosion-kernel", type=int, default=10)
    parser.add_argument("--disk-max-keypoints", type=int, default=4096)
    parser.add_argument("--lightglue-threshold", type=float, default=0.05)
    parser.add_argument("--keypoint-candidate-topk", type=int, default=150)
    parser.add_argument("--keypoint-min-matches", type=int, default=2)
    parser.add_argument("--max-positive-pairs", type=int, default=100000)
    parser.add_argument("--max-negative-pairs", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-grid", type=int, nargs="*", default=list(DEFAULT_K_GRID))
    parser.add_argument("--tau-grid", type=float, nargs="*", default=list(DEFAULT_TAU_GRID))
    return parser.parse_args()


def mutual_knn_components(sim: np.ndarray, k: int, tau: float) -> np.ndarray:
    n = sim.shape[0]
    if n == 0:
        return np.array([], dtype=np.int32)

    topk_mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        row = sim[i].copy()
        row[i] = -1.0
        k_eff = min(k, n - 1)
        if k_eff <= 0:
            continue
        idx = np.argpartition(row, -k_eff)[-k_eff:]
        idx = idx[row[idx] >= tau]
        topk_mask[i, idx] = True

    mutual = topk_mask & topk_mask.T
    np.fill_diagonal(mutual, True)
    graph = csr_matrix(mutual.astype(np.uint8))
    _, labels = connected_components(graph, directed=False, return_labels=True)
    return labels.astype(np.int32)


def tune_graph_params(sim_train: np.ndarray, labels_train: np.ndarray, k_grid: list[int], tau_grid: list[float]) -> tuple[int, float]:
    unique_ids = np.unique(labels_train)
    if len(unique_ids) < 6:
        return 10, 0.6

    inner_kf = GroupKFold(n_splits=3)
    best_score = -1.0
    best_params = (k_grid[0], tau_grid[0])
    for k in k_grid:
        for tau in tau_grid:
            scores = []
            try:
                for _, inner_val_idx in inner_kf.split(sim_train, labels_train, groups=labels_train):
                    sim_inner_val = sim_train[np.ix_(inner_val_idx, inner_val_idx)]
                    labels_inner_val = labels_train[inner_val_idx]
                    pred = mutual_knn_components(sim_inner_val, k=k, tau=tau)
                    scores.append(adjusted_rand_score(labels_inner_val, pred))
            except ValueError:
                continue
            mean_score = float(np.mean(scores)) if scores else -1.0
            if mean_score > best_score:
                best_score = mean_score
                best_params = (k, tau)
    return best_params


def evaluate_graph_cv(sim_primary: np.ndarray, sim_secondary: np.ndarray, labels: np.ndarray, args: argparse.Namespace) -> list[dict]:
    outer_kf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(args.seed)
    rows = []
    for fold_id, (train_idx, val_idx) in enumerate(outer_kf.split(sim_primary, labels, groups=labels)):
        labels_train = labels[train_idx]
        labels_val = labels[val_idx]
        sim_primary_train = sim_primary[np.ix_(train_idx, train_idx)]
        sim_primary_val = sim_primary[np.ix_(val_idx, val_idx)]
        sim_secondary_train = sim_secondary[np.ix_(train_idx, train_idx)]
        sim_secondary_val = sim_secondary[np.ix_(val_idx, val_idx)]

        primary_cal, primary_stats = fit_calibrator(
            sim_primary_train,
            labels_train,
            rng,
            args.calibration_method,
            max_positive_pairs=args.max_positive_pairs,
            max_negative_pairs=args.max_negative_pairs,
        )
        secondary_cal, secondary_stats = fit_calibrator(
            sim_secondary_train,
            labels_train,
            rng,
            args.calibration_method,
            max_positive_pairs=args.max_positive_pairs,
            max_negative_pairs=args.max_negative_pairs,
        )

        cal_primary_train = apply_calibration(sim_primary_train, primary_cal)
        cal_primary_val = apply_calibration(sim_primary_val, primary_cal)
        cal_secondary_train = apply_calibration(sim_secondary_train, secondary_cal)
        cal_secondary_val = apply_calibration(sim_secondary_val, secondary_cal)

        fused_train = (
            args.primary_weight * cal_primary_train + args.secondary_weight * cal_secondary_train
        ) / (args.primary_weight + args.secondary_weight)
        fused_val = (
            args.primary_weight * cal_primary_val + args.secondary_weight * cal_secondary_val
        ) / (args.primary_weight + args.secondary_weight)
        np.fill_diagonal(fused_train, 1.0)
        np.fill_diagonal(fused_val, 1.0)

        best_k, best_tau = tune_graph_params(fused_train, labels_train, args.k_grid, args.tau_grid)
        pred = mutual_knn_components(fused_val, k=best_k, tau=best_tau)
        rows.append({
            "fold_id": fold_id,
            "k_selected": int(best_k),
            "tau_selected": float(best_tau),
            "ARI_val": float(adjusted_rand_score(labels_val, pred)),
            "primary_calibration": primary_stats,
            "secondary_calibration": secondary_stats,
            **retrieval_metrics_from_similarity(fused_val, labels_val),
        })
    return rows


def main() -> None:
    args = parse_args()
    t0 = time.time()
    cfg = build_cfg(args)
    image_paths, labels = load_lynx_train(cfg)
    masks = load_masks(image_paths, cfg)

    primary_embs = extract_model_embeddings(image_paths, masks, cfg, args.primary_model)
    secondary_embs = extract_model_embeddings(image_paths, masks, cfg, args.secondary_model)
    sim_primary = compute_embedding_similarity(primary_embs)
    sim_secondary = compute_embedding_similarity(secondary_embs)

    fold_rows = evaluate_graph_cv(sim_primary, sim_secondary, labels, args)
    ari_vals = np.array([row["ARI_val"] for row in fold_rows], dtype=np.float64)
    summary = {
        "primary_model": args.primary_model,
        "secondary_model": args.secondary_model,
        "embedding_crop_mode": args.emb_crop_mode,
        "embedding_mask_background": not args.no_emb_mask_background,
        "primary_weight": args.primary_weight,
        "secondary_weight": args.secondary_weight,
        "calibration_method": args.calibration_method,
        "clustering_backend": "mutual_knn_components",
        "k_grid": args.k_grid,
        "tau_grid": args.tau_grid,
        "n_images": int(len(labels)),
        "n_identities": int(len(np.unique(labels))),
        "ARI_mean": float(ari_vals.mean()),
        "ARI_std": float(ari_vals.std()),
        "folds": fold_rows,
        "elapsed_seconds": time.time() - t0,
    }
    out_path = Path(args.output_dir) / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()