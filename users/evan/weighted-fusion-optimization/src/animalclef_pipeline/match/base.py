from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class MatchStats:
    num_matches: int
    num_inliers: int | None = None
    match_ratio: float | None = None
    inlier_ratio: float | None = None


class PairwiseMatcher(Protocol):
    def score_pair(self, *args: Any, **kwargs: Any) -> float:
        """Return a scalar pairwise similarity score."""
