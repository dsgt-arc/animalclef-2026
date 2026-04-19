"""Lynx Pipeline evaluation and retrieval diagnostics."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import GroupKFold

from .config import PipelineConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def fuse_similarities(
    sim_kp: np.ndarray,
    sim_emb: np.ndarray,
    sim_struct: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Weighted fusion with sparse-aware keypoint blending.

    For pairs where keypoint sim is available (>0), use full weighted fusion.
    For pairs where keypoint sim is 0 (unmatched), blend only emb + struct.
    """
    assert cfg.w_keypoint + cfg.w_embedding + cfg.w_structure > 0

    has_kp = sim_kp > 0  # mask of pairs with actual keypoint matches
    np.fill_diagonal(has_kp, False)

    # For pairs WITH keypoint matches: full weighted fusion
    w_total_full = cfg.w_keypoint + cfg.w_embedding + cfg.w_structure
    fused_full = (
        cfg.w_keypoint * sim_kp
        + cfg.w_embedding * sim_emb
        + cfg.w_structure * sim_struct
    ) / w_total_full

    # For pairs WITHOUT keypoint matches: emb + struct only
    w_total_partial = cfg.w_embedding + cfg.w_structure
    if w_total_partial > 0:
        fused_partial = (
            cfg.w_embedding * sim_emb
            + cfg.w_structure * sim_struct
        ) / w_total_partial
    else:
        fused_partial = sim_emb

    fused = np.where(has_kp, fused_full, fused_partial)
    np.fill_diagonal(fused, 1.0)

    kp_coverage = has_kp.sum() / max(has_kp.size - len(has_kp), 1)
    logger.info(
        "Fused similarity (w_kp=%.2f, w_emb=%.2f, w_struct=%.2f, kp_coverage=%.1f%%): "
        "min=%.4f, mean=%.4f, max=%.4f",
        cfg.w_keypoint, cfg.w_embedding, cfg.w_structure,
        kp_coverage * 100,
        fused[np.triu_indices_from(fused, k=1)].min(),
        fused[np.triu_indices_from(fused, k=1)].mean(),
        fused[np.triu_indices_from(fused, k=1)].max(),
    )
    return fused.astype(np.float32)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def similarity_to_distance(sim: np.ndarray) -> np.ndarray:
    """Convert similarity ∈ [0, 1] to distance ∈ [0, 1]."""
    dist = np.clip(1.0 - sim, 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(dist, 0.0)
    return dist


def run_agglomerative(dist: np.ndarray, n_clusters: int) -> np.ndarray:
    """Run agglomerative clustering with precomputed distance."""
    agg = AgglomerativeClustering(
        n_clusters=n_clusters, metric="precomputed", linkage="average",
    )
    return agg.fit_predict(dist)


def estimate_n_clusters(dist: np.ndarray, k_range: tuple[int, int] | None = None) -> int:
    """Estimate n_clusters using silhouette score on the distance matrix.

    No ground-truth labels required — works directly on the val set.
    """
    n = len(dist)
    lo = k_range[0] if k_range else 2
    hi = k_range[1] if k_range else min(n // 2, 200)
    hi = min(hi, n - 1)
    if lo >= hi:
        return max(2, lo)

    # Coarse grid (step ~5%  of range, at least 30 points)
    step = max(1, (hi - lo) // 40)
    coarse = list(range(lo, hi + 1, step))
    if coarse[-1] != hi:
        coarse.append(hi)

    best_score = -2.0
    best_k = lo
    for k in coarse:
        labels = run_agglomerative(dist, k)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(dist, labels, metric="precomputed")
        if score > best_score:
            best_score = score
            best_k = k

    # Fine grid around best
    fine_lo = max(lo, best_k - step)
    fine_hi = min(hi, best_k + step)
    for k in range(fine_lo, fine_hi + 1):
        if k in coarse:
            continue
        labels = run_agglomerative(dist, k)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(dist, labels, metric="precomputed")
        if score > best_score:
            best_score = score
            best_k = k

    return best_k


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    labels_true: np.ndarray,
    labels_pred: np.ndarray,
    sim_matrix: np.ndarray | None = None,
    ks: list[int] = (1, 5, 10),
) -> dict:
    """ARI + cluster diagnostics + retrieval metrics."""
    ari = adjusted_rand_score(labels_true, labels_pred)

    unique, counts = np.unique(labels_pred, return_counts=True)
    diag = {
        "n_pred_clusters": len(unique),
        "singleton_rate": float((counts == 1).sum()) / max(len(unique), 1),
        "median_cluster_size": float(np.median(counts)),
    }

    result = {"ARI": ari, **diag}

    # Retrieval metrics from similarity matrix
    if sim_matrix is not None:
        n = len(labels_true)
        sim = sim_matrix.copy()
        np.fill_diagonal(sim, -1.0)
        recall = {k: 0.0 for k in ks}
        ap_sum = 0.0
        for i in range(n):
            sorted_idx = np.argsort(sim[i])[::-1]
            sorted_labels = labels_true[sorted_idx]
            relevant = sorted_labels == labels_true[i]
            for k in ks:
                if relevant[:k].any():
                    recall[k] += 1.0
            cumrel = np.cumsum(relevant)
            positions = np.arange(1, n + 1)
            if relevant.any():
                prec_at_k = cumrel[relevant] / positions[relevant]
                ap_sum += prec_at_k.mean()
        for k in ks:
            result[f"Recall@{k}"] = recall[k] / n
        result["mAP"] = ap_sum / n

    return result


def build_failure_report(
    sim_matrix: np.ndarray,
    labels: np.ndarray,
    image_paths: list[str],
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """Build a ranked list of retrieval failures for manual inspection."""
    n = len(labels)
    sim = sim_matrix.copy()
    np.fill_diagonal(sim, -1.0)
    rows = []

    for i in range(n):
        ranked = np.argsort(sim[i])[::-1]
        top1 = int(ranked[0])
        relevant_positions = np.where(labels[ranked] == labels[i])[0]
        first_correct_rank = int(relevant_positions[0] + 1) if len(relevant_positions) else n
        top5_hits = int((labels[ranked[:5]] == labels[i]).sum())
        rows.append(
            {
                "query_index": i,
                "query_path": image_paths[i],
                "query_id": labels[i],
                "top1_index": top1,
                "top1_path": image_paths[top1],
                "top1_id": labels[top1],
                "top1_score": float(sim_matrix[i, top1]),
                "top1_correct": bool(labels[top1] == labels[i]),
                "first_correct_rank": first_correct_rank,
                "top5_hits": top5_hits,
            }
        )

    report = pd.DataFrame(rows)
    report = report.sort_values(
        by=["top1_correct", "first_correct_rank", "top1_score"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    return report.head(cfg.failure_report_top_n)


def save_failure_report(
    sim_matrix: np.ndarray,
    labels: np.ndarray,
    image_paths: list[str],
    cfg: PipelineConfig,
) -> Path:
    """Write the top retrieval failures to CSV for downstream review."""
    out_path = cfg.output_dir / "retrieval_failures.csv"
    build_failure_report(sim_matrix, labels, image_paths, cfg).to_csv(out_path, index=False)
    logger.info("Saved retrieval failure report to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Full CV evaluation
# ---------------------------------------------------------------------------

def evaluate_cv(
    fused_sim: np.ndarray,
    labels: np.ndarray,
    cfg: PipelineConfig,
) -> list[dict]:
    """5-fold GroupKFold evaluation. Returns list of per-fold metric dicts."""
    dist = similarity_to_distance(fused_sim)
    groups = labels
    unique_ids = np.unique(groups)

    if len(unique_ids) < cfg.n_outer_folds * 2:
        logger.warning("Too few IDs (%d) for %d-fold CV", len(unique_ids), cfg.n_outer_folds)
        return []

    outer_kf = GroupKFold(n_splits=cfg.n_outer_folds)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        outer_kf.split(np.arange(len(labels)), labels, groups=groups)
    ):
        n_true_val = len(np.unique(labels[val_idx]))
        logger.info("Fold %d: train=%d, val=%d, val_ids=%d",
                     fold, len(train_idx), len(val_idx), n_true_val)

        d_val = dist[np.ix_(val_idx, val_idx)]
        l_val = labels[val_idx]

        # Estimate n_clusters via silhouette on val distance matrix
        # Search range: centered on expected number of val IDs
        k_lo = max(2, n_true_val // 3)
        k_hi = min(n_true_val * 3, len(d_val) // 2)
        nc_star = estimate_n_clusters(d_val, k_range=(k_lo, k_hi))
        logger.info("  Fold %d: silhouette n_clusters=%d (true=%d)", fold, nc_star, n_true_val)

        pred_labels = run_agglomerative(d_val, nc_star)

        sim_val = fused_sim[np.ix_(val_idx, val_idx)]
        metrics = compute_metrics(l_val, pred_labels, sim_val, cfg.retrieval_ks)
        metrics["fold"] = fold
        metrics["n_clusters_est"] = nc_star
        metrics["n_clusters_true"] = n_true_val

        # Oracle: cluster with true n_clusters for diagnostics
        oracle_labels = run_agglomerative(d_val, n_true_val)
        metrics["ARI_oracle_k"] = adjusted_rand_score(l_val, oracle_labels)

        fold_results.append(metrics)

        logger.info(
            "  Fold %d: ARI=%.4f  ARI_oracle=%.4f  Recall@1=%.4f  mAP=%.4f",
            fold, metrics["ARI"], metrics["ARI_oracle_k"],
            metrics.get("Recall@1", 0), metrics.get("mAP", 0),
        )

    return fold_results
