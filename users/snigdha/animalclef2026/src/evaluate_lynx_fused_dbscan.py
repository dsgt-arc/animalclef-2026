#!/usr/bin/env python3
"""Evaluate a fused lynx similarity matrix with the historical DBSCAN ARI protocol."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold


EPS_GRID = np.linspace(0.05, 0.9, 100)


def run_dbscan(dist_matrix: np.ndarray, eps: float) -> np.ndarray:
    db = DBSCAN(eps=eps, min_samples=2, metric="precomputed", n_jobs=-1)
    labels = db.fit_predict(dist_matrix)
    next_label = labels.max() + 1 if labels.max() >= 0 else 0
    for idx in range(len(labels)):
        if labels[idx] == -1:
            labels[idx] = next_label
            next_label += 1
    return labels


def retrieval_metrics_from_similarity(sim: np.ndarray, labels_true: np.ndarray, ks=(1, 5, 10)) -> dict:
    labels_true = np.asarray(labels_true)
    n = len(labels_true)
    sim = sim.copy()
    np.fill_diagonal(sim, -1.0)

    recall = {k: 0.0 for k in ks}
    ap_sum = 0.0
    for i in range(n):
        sorted_idx = np.argsort(sim[i])[::-1]
        sorted_idx = sorted_idx[sorted_idx != i]
        sorted_labels = labels_true[sorted_idx]
        relevant = sorted_labels == labels_true[i]
        for k in ks:
            if relevant[:k].any():
                recall[k] += 1.0
        if relevant.any():
            cumrel = np.cumsum(relevant)
            positions = np.arange(1, len(sorted_idx) + 1)
            prec_at_k = cumrel[relevant] / positions[relevant]
            ap_sum += prec_at_k.mean()

    return {
        **{f"Recall@{k}": recall[k] / n for k in ks},
        "mAP": ap_sum / n,
    }


def tune_eps_inner(sim_train: np.ndarray, labels_train: np.ndarray, n_inner: int = 3) -> float:
    unique_ids = np.unique(labels_train)
    if len(unique_ids) < n_inner * 2:
        return float(np.median(EPS_GRID))

    inner_kf = GroupKFold(n_splits=n_inner)
    eps_scores = np.zeros(len(EPS_GRID), dtype=np.float64)
    try:
        for _, inner_val_idx in inner_kf.split(sim_train, labels_train, groups=labels_train):
            sim_inner_val = sim_train[np.ix_(inner_val_idx, inner_val_idx)]
            labels_inner_val = labels_train[inner_val_idx]
            dist_inner_val = np.clip(1.0 - sim_inner_val, 0.0, 2.0)
            for j, eps in enumerate(EPS_GRID):
                pred = run_dbscan(dist_inner_val, eps)
                eps_scores[j] += adjusted_rand_score(labels_inner_val, pred)
    except ValueError:
        return float(np.median(EPS_GRID))

    return float(EPS_GRID[np.argmax(eps_scores)])


def evaluate_similarity(sim: np.ndarray, labels: np.ndarray, n_outer: int = 5) -> list[dict]:
    rows = []
    outer_kf = GroupKFold(n_splits=n_outer)
    for fold_id, (train_idx, val_idx) in enumerate(outer_kf.split(sim, labels, groups=labels)):
        labels_train = labels[train_idx]
        labels_val = labels[val_idx]
        sim_train = sim[np.ix_(train_idx, train_idx)]
        sim_val = sim[np.ix_(val_idx, val_idx)]
        eps_star = tune_eps_inner(sim_train, labels_train)
        dist_val = np.clip(1.0 - sim_val, 0.0, 2.0)
        pred = run_dbscan(dist_val, eps_star)
        retr = retrieval_metrics_from_similarity(sim_val, labels_val)
        rows.append({
            "fold_id": fold_id,
            "eps_selected": eps_star,
            "ARI_val": adjusted_rand_score(labels_val, pred),
            **retr,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--similarity", required=True)
    parser.add_argument("--metadata", default="metadata.csv")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    sim = np.load(args.similarity)
    meta = pd.read_csv(data_dir / args.metadata)
    lynx_train = meta[(meta["species"] == "lynx") & (meta["split"] == "train")].dropna(subset=["identity"]).reset_index(drop=True)
    labels = lynx_train["identity"].to_numpy()

    rows = evaluate_similarity(sim, labels)
    ari_vals = np.array([r["ARI_val"] for r in rows], dtype=np.float64)
    summary = {
        "ARI_mean": float(ari_vals.mean()),
        "ARI_std": float(ari_vals.std()),
        "folds": rows,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()