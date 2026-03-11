from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def build_edge_list(
    pairs: list[tuple[int, int]],
    *,
    undirected: bool = True,
    drop_self_loops: bool = True,
) -> list[tuple[int, int]]:
    edge_set: set[tuple[int, int]] = set()
    for i, j in pairs:
        a = int(i)
        b = int(j)
        if drop_self_loops and a == b:
            continue
        if undirected:
            a, b = (a, b) if a < b else (b, a)
        edge_set.add((a, b))
    return sorted(edge_set)


def build_adjacency_from_pairs(
    n_nodes: int,
    pairs: list[tuple[int, int]] | None,
    *,
    weights: np.ndarray | None = None,
    symmetric: bool = True,
    dtype: np.dtype | type = np.float32,
) -> csr_matrix:
    n = int(n_nodes)
    if n < 0:
        raise ValueError(f"n_nodes must be >= 0, got {n_nodes}")
    if not pairs:
        return csr_matrix((n, n), dtype=dtype)

    edges = build_edge_list(pairs, undirected=bool(symmetric), drop_self_loops=True)
    m = len(edges)
    if weights is None:
        w = np.ones((m,), dtype=dtype)
    else:
        if len(weights) != len(pairs):
            raise ValueError(f"weights length must match pairs length, got {len(weights)} vs {len(pairs)}")
        # Re-map first-seen edge weights after canonicalization.
        edge_to_w: dict[tuple[int, int], float] = {}
        for (i, j), ww in zip(pairs, weights):
            a = int(i)
            b = int(j)
            if a == b:
                continue
            if symmetric:
                a, b = (a, b) if a < b else (b, a)
            edge_to_w.setdefault((a, b), float(ww))
        w = np.asarray([edge_to_w[e] for e in edges], dtype=dtype)

    if symmetric:
        rows = np.empty((2 * m,), dtype=np.int32)
        cols = np.empty((2 * m,), dtype=np.int32)
        data = np.empty((2 * m,), dtype=dtype)
        t = 0
        for idx, (i, j) in enumerate(edges):
            rows[t], cols[t], data[t] = i, j, w[idx]
            rows[t + 1], cols[t + 1], data[t + 1] = j, i, w[idx]
            t += 2
    else:
        rows = np.asarray([i for i, _ in edges], dtype=np.int32)
        cols = np.asarray([j for _, j in edges], dtype=np.int32)
        data = w

    return coo_matrix((data, (rows, cols)), shape=(n, n), dtype=dtype).tocsr()


def build_connectivity_from_pairs(
    n_nodes: int,
    pairs: list[tuple[int, int]] | None,
) -> csr_matrix | None:
    if not pairs:
        return None
    return build_adjacency_from_pairs(
        n_nodes=n_nodes,
        pairs=pairs,
        symmetric=True,
        dtype=np.int8,
    )


def graph_stats(n_nodes: int, pairs: list[tuple[int, int]]) -> dict[str, float | int]:
    edges = build_edge_list(pairs, undirected=True, drop_self_loops=True)
    deg = np.zeros(int(n_nodes), dtype=np.int32)
    for i, j in edges:
        if 0 <= i < len(deg):
            deg[i] += 1
        if 0 <= j < len(deg):
            deg[j] += 1
    nonzero = deg[deg > 0]
    return {
        "n_nodes": int(n_nodes),
        "n_edges": int(len(edges)),
        "mean_degree": float(deg.mean()) if deg.size else 0.0,
        "mean_degree_nonzero": float(nonzero.mean()) if nonzero.size else 0.0,
        "max_degree": float(deg.max()) if deg.size else 0.0,
        "n_isolated_nodes": int(np.sum(deg == 0)),
    }


__all__ = [
    "build_edge_list",
    "build_adjacency_from_pairs",
    "build_connectivity_from_pairs",
    "graph_stats",
]
