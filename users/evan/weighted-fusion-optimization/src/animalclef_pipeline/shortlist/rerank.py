from __future__ import annotations

import numpy as np


def normalize_retrieval_rerank_method(method: str) -> str:
    value = str(method).strip().lower()
    if value in {"none", "off", "disabled"}:
        return "none"
    if value in {"k-reciprocal-jaccard", "k_reciprocal", "k_reciprocal_jaccard"}:
        return "k_reciprocal_jaccard"
    raise ValueError(
        "Unsupported retrieval rerank method "
        f"{method!r}. Supported values: none, k_reciprocal_jaccard"
    )


def _prepare_dense_distance(sim01: np.ndarray) -> np.ndarray:
    work = np.asarray(sim01, dtype=np.float32)
    if work.ndim != 2 or work.shape[0] != work.shape[1]:
        raise ValueError(f"sim01 must be a square matrix, got shape={work.shape}")
    if work.size == 0:
        return work.copy()

    clipped = np.clip(work, 0.0, 1.0)
    dist = 1.0 - clipped
    np.fill_diagonal(dist, 0.0)

    col_max = np.max(dist, axis=0)
    col_max[col_max <= 0.0] = 1.0
    normalized = (dist / col_max).T.astype(np.float32)
    np.fill_diagonal(normalized, 0.0)
    return normalized


def k_reciprocal_jaccard_rerank(
    sim01: np.ndarray,
    *,
    k1: int,
    k2: int,
    lambda_value: float,
) -> np.ndarray:
    original_dist = _prepare_dense_distance(sim01)
    n = int(original_dist.shape[0])
    if n <= 1:
        return np.asarray(sim01, dtype=np.float32).copy()

    k1_eff = min(max(1, int(k1)), max(1, n - 1))
    k2_eff = min(max(1, int(k2)), n)

    initial_rank = np.argsort(original_dist, axis=1).astype(np.int32)
    v = np.zeros_like(original_dist, dtype=np.float32)
    half_k = max(1, int(np.rint(k1_eff / 2.0)))

    for i in range(n):
        forward = initial_rank[i, : k1_eff + 1]
        backward = initial_rank[forward, : k1_eff + 1]
        reciprocal = forward[np.where(backward == i)[0]]
        expansion = reciprocal
        for candidate in reciprocal:
            candidate = int(candidate)
            cand_forward = initial_rank[candidate, : half_k + 1]
            cand_backward = initial_rank[cand_forward, : half_k + 1]
            cand_reciprocal = cand_forward[np.where(cand_backward == candidate)[0]]
            if cand_reciprocal.size == 0:
                continue
            overlap = np.intersect1d(cand_reciprocal, reciprocal)
            if overlap.size > (2.0 / 3.0) * cand_reciprocal.size:
                expansion = np.append(expansion, cand_reciprocal)
        expansion = np.unique(expansion.astype(np.int32))
        weights = np.exp(-original_dist[i, expansion])
        denom = float(np.sum(weights))
        if denom <= 0.0:
            continue
        v[i, expansion] = weights / denom

    if k2_eff > 1:
        v_qe = np.zeros_like(v, dtype=np.float32)
        for i in range(n):
            neighbors = initial_rank[i, :k2_eff]
            v_qe[i, :] = np.mean(v[neighbors, :], axis=0)
        v = v_qe

    inv_index = [np.where(v[:, j] != 0)[0] for j in range(n)]
    jaccard_dist = np.zeros_like(original_dist, dtype=np.float32)
    for i in range(n):
        temp_min = np.zeros((n,), dtype=np.float32)
        nonzero = np.where(v[i, :] != 0)[0]
        for nz in nonzero:
            images = inv_index[int(nz)]
            temp_min[images] += np.minimum(v[i, int(nz)], v[images, int(nz)])
        jaccard_dist[i] = 1.0 - temp_min / np.maximum(1e-12, 2.0 - temp_min)

    final_dist = jaccard_dist * (1.0 - float(lambda_value)) + original_dist * float(lambda_value)
    final_dist = 0.5 * (final_dist + final_dist.T)
    np.fill_diagonal(final_dist, 0.0)
    reranked = np.clip(1.0 - final_dist, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(reranked, 1.0)
    return reranked


def apply_retrieval_rerank(sim01: np.ndarray, rerank_cfg) -> tuple[np.ndarray, dict[str, object]]:
    method = normalize_retrieval_rerank_method(getattr(rerank_cfg, "method", "none"))
    n = int(np.asarray(sim01).shape[0]) if np.asarray(sim01).ndim == 2 else 0
    metadata: dict[str, object] = {
        "method": method,
        "applied": False,
        "k1": int(getattr(rerank_cfg, "k1", 20)),
        "k2": int(getattr(rerank_cfg, "k2", 6)),
        "lambda_value": float(getattr(rerank_cfg, "lambda_value", 0.3)),
        "k1_effective": None,
        "k2_effective": None,
        "n_items": int(n),
        "reason": "disabled" if method == "none" else None,
    }
    sim_work = np.asarray(sim01, dtype=np.float32)
    if method == "none":
        return sim_work.copy(), metadata
    if sim_work.ndim != 2 or sim_work.shape[0] != sim_work.shape[1]:
        raise ValueError(f"sim01 must be a square matrix, got shape={sim_work.shape}")
    if n <= 1:
        metadata["reason"] = "insufficient_items"
        return sim_work.copy(), metadata

    metadata["k1_effective"] = int(min(max(1, metadata["k1"]), max(1, n - 1)))
    metadata["k2_effective"] = int(min(max(1, metadata["k2"]), n))
    metadata["reason"] = None
    reranked = k_reciprocal_jaccard_rerank(
        sim_work,
        k1=int(metadata["k1"]),
        k2=int(metadata["k2"]),
        lambda_value=float(metadata["lambda_value"]),
    )
    metadata["applied"] = True
    return reranked, metadata


def top_b_from_knn(indices: np.ndarray, scores: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, int]:
    if b < 1:
        raise ValueError(f"retrieval.b must be >= 1, got {b}")
    if indices.shape != scores.shape:
        raise ValueError(
            f"indices and scores must have matching shape, got {indices.shape} vs {scores.shape}"
        )

    b_eff = min(int(b), int(indices.shape[1]))
    return indices[:, :b_eff], scores[:, :b_eff], b_eff


__all__ = [
    "apply_retrieval_rerank",
    "k_reciprocal_jaccard_rerank",
    "normalize_retrieval_rerank_method",
    "top_b_from_knn",
]
