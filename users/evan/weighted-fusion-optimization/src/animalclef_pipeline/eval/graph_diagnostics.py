from __future__ import annotations

import numpy as np

from ..graph import build_edge_list, graph_stats


def _canonical_valid_edges(
    n_nodes: int,
    pairs: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    edges = build_edge_list(pairs, undirected=True, drop_self_loops=True)
    n = int(n_nodes)
    return [(i, j) for i, j in edges if 0 <= i < n and 0 <= j < n]


def cross_identity_edge_rate(
    pairs: list[tuple[int, int]],
    labels: np.ndarray,
) -> float:
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels.shape}")
    n = int(labels.shape[0])
    if n == 0:
        return 0.0

    edges = _canonical_valid_edges(n, pairs)
    if not edges:
        return 0.0
    cross = sum(1 for i, j in edges if labels[i] != labels[j])
    return float(cross / len(edges))


def _bridge_edge_ids(
    n_nodes: int,
    edges: list[tuple[int, int]],
) -> set[int]:
    n = int(n_nodes)
    if n <= 0 or not edges:
        return set()

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for edge_id, (u, v) in enumerate(edges):
        adj[u].append((v, edge_id))
        adj[v].append((u, edge_id))

    tin = [-1] * n
    low = [-1] * n
    timer = 0
    bridges: set[int] = set()

    def dfs(v: int, parent_edge: int) -> None:
        nonlocal timer
        tin[v] = timer
        low[v] = timer
        timer += 1
        for to, edge_id in adj[v]:
            if edge_id == parent_edge:
                continue
            if tin[to] != -1:
                low[v] = min(low[v], tin[to])
                continue
            dfs(to, edge_id)
            low[v] = min(low[v], low[to])
            if low[to] > tin[v]:
                bridges.add(edge_id)

    for v in range(n):
        if tin[v] == -1:
            dfs(v, -1)
    return bridges


def bridge_risk_count(
    n_nodes: int,
    pairs: list[tuple[int, int]],
    *,
    min_dense_degree: int = 3,
    max_shared_neighbors: int = 0,
) -> int:
    """Count weakly-supported bridge edges connecting dense neighborhoods."""
    edges = _canonical_valid_edges(n_nodes, pairs)
    if not edges:
        return 0

    n = int(n_nodes)
    adj_sets: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    bridge_ids = _bridge_edge_ids(n, edges)
    if not bridge_ids:
        return 0

    dense_degree = max(1, int(min_dense_degree))
    weak_shared = max(0, int(max_shared_neighbors))
    risk = 0
    for edge_id in bridge_ids:
        u, v = edges[edge_id]
        if len(adj_sets[u]) < dense_degree or len(adj_sets[v]) < dense_degree:
            continue
        shared = len(adj_sets[u].intersection(adj_sets[v]))
        if shared <= weak_shared:
            risk += 1
    return int(risk)


def graph_edge_diagnostics(
    *,
    n_nodes: int,
    pairs_before_prune: list[tuple[int, int]],
    pairs_after_prune: list[tuple[int, int]] | None = None,
    labels: np.ndarray | None = None,
    min_dense_degree: int = 3,
    max_shared_neighbors: int = 0,
) -> dict[str, float | int | None]:
    before_edges = _canonical_valid_edges(n_nodes, pairs_before_prune)
    after_edges = (
        _canonical_valid_edges(n_nodes, pairs_after_prune)
        if pairs_after_prune is not None
        else before_edges
    )

    stats_before = graph_stats(int(n_nodes), before_edges)
    stats_after = graph_stats(int(n_nodes), after_edges)
    n_before = int(stats_before["n_edges"])
    n_after = int(stats_after["n_edges"])
    pruned = max(0, n_before - n_after)
    keep_rate = float(n_after / max(1, n_before))
    prune_rate = float(pruned / max(1, n_before))

    bridge_before = bridge_risk_count(
        int(n_nodes),
        before_edges,
        min_dense_degree=min_dense_degree,
        max_shared_neighbors=max_shared_neighbors,
    )
    bridge_after = bridge_risk_count(
        int(n_nodes),
        after_edges,
        min_dense_degree=min_dense_degree,
        max_shared_neighbors=max_shared_neighbors,
    )

    cross_before: float | None = None
    cross_after: float | None = None
    if labels is not None:
        labels = np.asarray(labels)
        if labels.ndim != 1:
            raise ValueError(f"labels must be 1D, got shape {labels.shape}")
        if labels.shape[0] != int(n_nodes):
            raise ValueError(
                f"labels length must match n_nodes, got {labels.shape[0]} vs {int(n_nodes)}"
            )
        cross_before = cross_identity_edge_rate(before_edges, labels)
        cross_after = cross_identity_edge_rate(after_edges, labels)

    return {
        "n_nodes": int(n_nodes),
        "n_edges_before_prune": n_before,
        "n_edges_after_prune": n_after,
        "n_edges_pruned": int(pruned),
        "edge_keep_rate": keep_rate,
        "edge_prune_rate": prune_rate,
        "mean_degree_before_prune": float(stats_before["mean_degree"]),
        "max_degree_before_prune": float(stats_before["max_degree"]),
        "mean_degree_after_prune": float(stats_after["mean_degree"]),
        "max_degree_after_prune": float(stats_after["max_degree"]),
        "cross_identity_edge_rate_before_prune": cross_before,
        "cross_identity_edge_rate_after_prune": cross_after,
        "bridge_risk_count_before_prune": int(bridge_before),
        "bridge_risk_rate_before_prune": float(bridge_before / max(1, n_before)),
        "bridge_risk_count_after_prune": int(bridge_after),
        "bridge_risk_rate_after_prune": float(bridge_after / max(1, n_after)),
    }


__all__ = [
    "cross_identity_edge_rate",
    "bridge_risk_count",
    "graph_edge_diagnostics",
]
