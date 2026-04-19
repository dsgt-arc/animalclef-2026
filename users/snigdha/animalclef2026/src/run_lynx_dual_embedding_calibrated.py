#!/usr/bin/env python3
"""Run a calibrated dual-embedding lynx experiment with historical DBSCAN CV."""
from __future__ import annotations
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import DBSCAN
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold


sys.path.insert(0, str(Path(__file__).resolve().parent))


EPS_GRID = np.linspace(0.05, 0.9, 100)


class BetaCalibrationModel:
    """Simple beta calibration on similarity scores mapped to [0, 1]."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.model = LogisticRegression(max_iter=1000)

    def _to_unit_interval(self, scores: np.ndarray) -> np.ndarray:
        return np.clip((scores + 1.0) / 2.0, self.eps, 1.0 - self.eps)

    def _features(self, scores: np.ndarray) -> np.ndarray:
        unit_scores = self._to_unit_interval(scores)
        return np.column_stack([
            np.log(unit_scores),
            -np.log1p(-unit_scores),
        ])

    def fit(self, scores: np.ndarray, targets: np.ndarray) -> "BetaCalibrationModel":
        self.model.fit(self._features(scores), targets)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._features(scores))[:, 1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--metadata", type=str, default="metadata.csv")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--primary-model", type=str, default="miewid-msv3",
                        choices=["megadescriptor-l-384", "miewid-msv3", "dinov2"])
    parser.add_argument("--secondary-model", type=str, default="megadescriptor-l-384",
                        choices=["megadescriptor-l-384", "miewid-msv3", "dinov2"])
    parser.add_argument("--emb-crop-mode", type=str, default="torso", choices=["none", "torso"])
    parser.add_argument("--no-emb-mask-background", action="store_true")
    parser.add_argument("--emb-msrcr", action="store_true",
                        help="Apply MSRCR nighttime enhancement before embedding extraction")
    parser.add_argument("--primary-weight", type=float, default=0.5)
    parser.add_argument("--secondary-weight", type=float, default=0.5)
    parser.add_argument("--local-weight", type=float, default=0.0)
    parser.add_argument("--calibration-method", type=str, default="isotonic",
                        choices=["isotonic", "beta", "none"])
    parser.add_argument("--erosion-kernel", type=int, default=10)
    parser.add_argument("--disk-max-keypoints", type=int, default=4096)
    parser.add_argument("--lightglue-threshold", type=float, default=0.05)
    parser.add_argument("--keypoint-candidate-topk", type=int, default=150)
    parser.add_argument("--keypoint-min-matches", type=int, default=2)
    parser.add_argument("--max-positive-pairs", type=int, default=100000)
    parser.add_argument("--max-negative-pairs", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_cfg(args: argparse.Namespace):
    from lynx_pipeline.config import PipelineConfig

    cache_dir = Path(args.cache_dir) if args.cache_dir else PipelineConfig.cache_dir
    cfg = PipelineConfig(
        data_dir=Path(args.data_dir),
        metadata_csv=args.metadata,
        output_dir=Path(args.output_dir),
        cache_dir=cache_dir,
        device=args.device,
        batch_size=args.batch_size,
        emb_crop_mode=args.emb_crop_mode,
        emb_mask_background=not args.no_emb_mask_background,
        emb_msrcr=args.emb_msrcr,
        erosion_kernel_size=args.erosion_kernel,
        disk_max_keypoints=args.disk_max_keypoints,
        lightglue_match_threshold=args.lightglue_threshold,
        keypoint_candidate_topk=args.keypoint_candidate_topk,
        keypoint_min_matches=args.keypoint_min_matches,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def load_lynx_train(cfg) -> tuple[list[str], np.ndarray]:
    meta = pd.read_csv(cfg.data_dir / cfg.metadata_csv)
    lynx_train = meta[(meta["species"] == "lynx") & (meta["split"] == "train")].copy()
    lynx_train = lynx_train.dropna(subset=["identity"]).reset_index(drop=True)
    image_paths = [str(cfg.data_dir / p) for p in lynx_train["path"].tolist()]
    labels = lynx_train["identity"].to_numpy()
    return image_paths, labels


def load_masks(image_paths: list[str], cfg) -> list[np.ndarray]:
    masks = []
    mask_cache = cfg.cache_dir / "masks"
    for image_path in image_paths:
        stem = Path(image_path).stem
        cached = mask_cache / f"{stem}_mask.npz"
        if cached.exists():
            masks.append(np.load(cached)["mask"])
            continue
        with Image.open(image_path) as img:
            masks.append(np.ones((img.height, img.width), dtype=np.uint8))
    return masks


def embedding_cache_path(cfg, model_name: str) -> Path:
    return cfg.cache_dir / (
        f"{model_name}_embs_{cfg.emb_crop_mode}_maskbg{int(cfg.emb_mask_background)}"
        f"_msrcr{int(cfg.emb_msrcr)}.npy"
    )


def keypoint_cache_path(cfg, coarse_tag: str) -> Path:
    return cfg.cache_dir / (
        f"keypoint_sim_dual_{coarse_tag}_topk{cfg.keypoint_candidate_topk}_"
        f"maxkp{cfg.disk_max_keypoints}_lg{cfg.lightglue_match_threshold:.2f}_"
        f"minm{cfg.keypoint_min_matches}_erode{cfg.erosion_kernel_size}.npy"
    )


def build_local_similarity(
    image_paths: list[str],
    masks: list[np.ndarray],
    sim_primary: np.ndarray,
    sim_secondary: np.ndarray,
    cfg,
    args: argparse.Namespace,
) -> np.ndarray:
    from lynx_pipeline.keypoints import (
        compute_keypoint_similarity_matrix,
        extract_all_keypoints,
        get_topk_candidate_pairs,
    )
    from lynx_pipeline.mask_erosion import erode_masks

    coarse = fuse_similarities(
        sim_primary,
        sim_secondary,
        None,
        args.primary_weight,
        args.secondary_weight,
        0.0,
    )
    coarse_tag = f"p{int(round(args.primary_weight * 100)):02d}_s{int(round(args.secondary_weight * 100)):02d}"
    sim_cache = keypoint_cache_path(cfg, coarse_tag)
    if sim_cache.exists():
        return np.load(sim_cache)

    masks_eroded = erode_masks(masks, cfg)
    kp_cache = cfg.cache_dir / f"disk_keypoints_dual_maxkp{cfg.disk_max_keypoints}_erode{cfg.erosion_kernel_size}.npz"
    kp_data = extract_all_keypoints(image_paths, masks_eroded, cfg, cache_path=kp_cache)
    candidate_pairs = get_topk_candidate_pairs(coarse, k=cfg.keypoint_candidate_topk)
    sim_local = compute_keypoint_similarity_matrix(kp_data, cfg, candidate_pairs=candidate_pairs)
    np.save(sim_cache, sim_local)
    return sim_local


def extract_model_embeddings(
    image_paths: list[str],
    masks: list[np.ndarray],
    cfg,
    model_name: str,
) -> np.ndarray:
    from lynx_pipeline.embeddings import extract_global_embeddings

    model_cfg = replace(cfg, emb_model=model_name)
    return extract_global_embeddings(
        image_paths,
        masks,
        model_cfg,
        cache_path=embedding_cache_path(model_cfg, model_name),
    )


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


def sample_pair_scores(
    sim: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    max_positive_pairs: int,
    max_negative_pairs: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    triu_i, triu_j = np.triu_indices(len(labels), k=1)
    same_mask = labels[triu_i] == labels[triu_j]
    pos_idx = np.flatnonzero(same_mask)
    neg_idx = np.flatnonzero(~same_mask)

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Need both positive and negative pairs for calibration")

    pos_take = pos_idx if len(pos_idx) <= max_positive_pairs else rng.choice(pos_idx, size=max_positive_pairs, replace=False)
    neg_take = neg_idx if len(neg_idx) <= max_negative_pairs else rng.choice(neg_idx, size=max_negative_pairs, replace=False)

    pair_idx = np.concatenate([pos_take, neg_take])
    y = np.concatenate([
        np.ones(len(pos_take), dtype=np.int32),
        np.zeros(len(neg_take), dtype=np.int32),
    ])
    order = rng.permutation(len(pair_idx))
    pair_idx = pair_idx[order]
    y = y[order]
    scores = sim[triu_i[pair_idx], triu_j[pair_idx]]
    return scores.astype(np.float64), y.astype(np.int32), len(pos_take), len(neg_take)


def fit_calibrator(
    sim: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    calibration_method: str,
    max_positive_pairs: int,
    max_negative_pairs: int,
) -> tuple[object, dict]:
    scores, targets, n_pos, n_neg = sample_pair_scores(
        sim,
        labels,
        rng,
        max_positive_pairs=max_positive_pairs,
        max_negative_pairs=max_negative_pairs,
    )
    if calibration_method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(scores, targets)
    elif calibration_method == "beta":
        calibrator = BetaCalibrationModel().fit(scores, targets)
    else:
        calibrator = None
    return calibrator, {
        "n_positive_pairs": int(n_pos),
        "n_negative_pairs": int(n_neg),
    }


def apply_calibration(sim: np.ndarray, calibrator: object | None) -> np.ndarray:
    if calibrator is None:
        calibrated = ((sim + 1.0) / 2.0).astype(np.float32)
    else:
        calibrated = calibrator.predict(sim.reshape(-1)).reshape(sim.shape).astype(np.float32)
    calibrated = np.clip(calibrated, 0.0, 1.0)
    np.fill_diagonal(calibrated, 1.0)
    return calibrated


def fuse_similarities(
    sim_primary: np.ndarray,
    sim_secondary: np.ndarray,
    sim_local: np.ndarray | None,
    weight_primary: float,
    weight_secondary: float,
    weight_local: float,
) -> np.ndarray:
    weight_sum = weight_primary + weight_secondary + weight_local
    if weight_sum <= 0:
        raise ValueError("At least one branch weight must be positive")
    fused = weight_primary * sim_primary + weight_secondary * sim_secondary
    if sim_local is not None and weight_local > 0:
        fused = fused + weight_local * sim_local
    fused = fused / weight_sum
    np.fill_diagonal(fused, 1.0)
    return fused.astype(np.float32)


def tune_eps_inner(sim_train: np.ndarray, labels_train: np.ndarray, n_inner: int = 3) -> float:
    unique_ids = np.unique(labels_train)
    if len(unique_ids) < n_inner * 2:
        return float(np.median(EPS_GRID))

    inner_kf = GroupKFold(n_splits=n_inner)
    eps_scores = np.zeros(len(EPS_GRID), dtype=np.float64)
    for _, inner_val_idx in inner_kf.split(sim_train, labels_train, groups=labels_train):
        sim_inner_val = sim_train[np.ix_(inner_val_idx, inner_val_idx)]
        labels_inner_val = labels_train[inner_val_idx]
        dist_inner_val = np.clip(1.0 - sim_inner_val, 0.0, 2.0)
        for j, eps in enumerate(EPS_GRID):
            pred = run_dbscan(dist_inner_val, eps)
            eps_scores[j] += adjusted_rand_score(labels_inner_val, pred)
    return float(EPS_GRID[np.argmax(eps_scores)])


def evaluate_fold(
    sim_primary: np.ndarray,
    sim_secondary: np.ndarray,
    sim_local: np.ndarray | None,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> dict:
    labels_train = labels[train_idx]
    labels_val = labels[val_idx]

    sim_primary_train = sim_primary[np.ix_(train_idx, train_idx)]
    sim_primary_val = sim_primary[np.ix_(val_idx, val_idx)]
    sim_secondary_train = sim_secondary[np.ix_(train_idx, train_idx)]
    sim_secondary_val = sim_secondary[np.ix_(val_idx, val_idx)]
    sim_local_train = sim_local[np.ix_(train_idx, train_idx)] if sim_local is not None else None
    sim_local_val = sim_local[np.ix_(val_idx, val_idx)] if sim_local is not None else None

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
    if sim_local_train is not None and args.local_weight > 0:
        local_cal, local_stats = fit_calibrator(
            sim_local_train,
            labels_train,
            rng,
            args.calibration_method,
            max_positive_pairs=args.max_positive_pairs,
            max_negative_pairs=args.max_negative_pairs,
        )
    else:
        local_cal, local_stats = None, None

    cal_primary_train = apply_calibration(sim_primary_train, primary_cal)
    cal_primary_val = apply_calibration(sim_primary_val, primary_cal)
    cal_secondary_train = apply_calibration(sim_secondary_train, secondary_cal)
    cal_secondary_val = apply_calibration(sim_secondary_val, secondary_cal)
    cal_local_train = apply_calibration(sim_local_train, local_cal) if sim_local_train is not None else None
    cal_local_val = apply_calibration(sim_local_val, local_cal) if sim_local_val is not None else None

    fused_train = fuse_similarities(
        cal_primary_train,
        cal_secondary_train,
        cal_local_train,
        args.primary_weight,
        args.secondary_weight,
        args.local_weight,
    )
    fused_val = fuse_similarities(
        cal_primary_val,
        cal_secondary_val,
        cal_local_val,
        args.primary_weight,
        args.secondary_weight,
        args.local_weight,
    )

    eps_star = tune_eps_inner(fused_train, labels_train)
    pred = run_dbscan(np.clip(1.0 - fused_val, 0.0, 2.0), eps_star)
    retrieval = retrieval_metrics_from_similarity(fused_val, labels_val)
    return {
        "eps_selected": eps_star,
        "ARI_val": float(adjusted_rand_score(labels_val, pred)),
        "primary_calibration": primary_stats,
        "secondary_calibration": secondary_stats,
        "local_calibration": local_stats,
        **retrieval,
    }


def evaluate_cv(
    sim_primary: np.ndarray,
    sim_secondary: np.ndarray,
    sim_local: np.ndarray | None,
    labels: np.ndarray,
    args: argparse.Namespace,
) -> list[dict]:
    outer_kf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(args.seed)
    rows = []
    for fold_id, (train_idx, val_idx) in enumerate(outer_kf.split(sim_primary, labels, groups=labels)):
        row = evaluate_fold(sim_primary, sim_secondary, sim_local, labels, train_idx, val_idx, args, rng)
        row["fold_id"] = fold_id
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    t0 = time.time()

    from lynx_pipeline.embeddings import compute_embedding_similarity

    cfg = build_cfg(args)
    image_paths, labels = load_lynx_train(cfg)
    masks = load_masks(image_paths, cfg)

    primary_embs = extract_model_embeddings(image_paths, masks, cfg, args.primary_model)
    secondary_embs = extract_model_embeddings(image_paths, masks, cfg, args.secondary_model)

    sim_primary = compute_embedding_similarity(primary_embs)
    sim_secondary = compute_embedding_similarity(secondary_embs)
    sim_local = None
    if args.local_weight > 0:
        sim_local = build_local_similarity(image_paths, masks, sim_primary, sim_secondary, cfg, args)

    fold_rows = evaluate_cv(sim_primary, sim_secondary, sim_local, labels, args)
    ari_vals = np.array([row["ARI_val"] for row in fold_rows], dtype=np.float64)

    summary = {
        "primary_model": args.primary_model,
        "secondary_model": args.secondary_model,
        "embedding_crop_mode": args.emb_crop_mode,
        "embedding_mask_background": not args.no_emb_mask_background,
        "primary_weight": args.primary_weight,
        "secondary_weight": args.secondary_weight,
        "local_weight": args.local_weight,
        "calibration_method": args.calibration_method,
        "erosion_kernel": args.erosion_kernel,
        "disk_max_keypoints": args.disk_max_keypoints,
        "lightglue_threshold": args.lightglue_threshold,
        "keypoint_candidate_topk": args.keypoint_candidate_topk,
        "keypoint_min_matches": args.keypoint_min_matches,
        "max_positive_pairs": args.max_positive_pairs,
        "max_negative_pairs": args.max_negative_pairs,
        "n_images": int(len(labels)),
        "n_identities": int(len(np.unique(labels))),
        "ARI_mean": float(ari_vals.mean()),
        "ARI_std": float(ari_vals.std()),
        "folds": fold_rows,
        "elapsed_seconds": time.time() - t0,
    }

    out_path = cfg.output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()