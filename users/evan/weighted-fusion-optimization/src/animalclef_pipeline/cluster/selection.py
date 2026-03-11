from __future__ import annotations


def is_better_candidate(
    *,
    ari: float,
    recall: float,
    n_clusters: int,
    best_ari: float,
    best_recall: float,
    best_n_clusters: int,
    ari_tie_margin: float = 0.002,
) -> bool:
    if ari > best_ari + float(ari_tie_margin):
        return True
    if abs(ari - best_ari) > float(ari_tie_margin):
        return False
    if recall > best_recall + 1e-12:
        return True
    if abs(recall - best_recall) > 1e-12:
        return False
    return int(n_clusters) < int(best_n_clusters)


__all__ = [
    "is_better_candidate",
]
