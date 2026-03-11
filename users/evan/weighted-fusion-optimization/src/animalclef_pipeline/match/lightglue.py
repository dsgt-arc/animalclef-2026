from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def build_wildlife_counts_collector(count_thresholds: Sequence[float]) -> Any:
    from wildlife_tools.similarity import CollectCounts

    return CollectCounts(thresholds=tuple(float(x) for x in count_thresholds))


def build_wildlife_lightglue_matcher(
    *,
    features: str,
    device: str,
    batch_size: int,
    num_workers: int,
    count_thresholds: Sequence[float],
    init_threshold: float = 0.1,
    collector: Any | None = None,
) -> Any:
    from wildlife_tools.similarity import MatchLightGlue

    effective_collector = collector or build_wildlife_counts_collector(count_thresholds)
    return MatchLightGlue(
        features=str(features),
        init_threshold=float(init_threshold),
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        collector=effective_collector,
        tqdm_silent=False,
        device=str(device),
    )


def build_kornia_lightglue_matcher(
    features: str,
    *,
    device: str,
) -> Any:
    import kornia.feature as KF

    matcher = KF.LightGlueMatcher(features=str(features))
    if hasattr(matcher, "to"):
        matcher = matcher.to(device)
    if hasattr(matcher, "eval"):
        matcher = matcher.eval()
    return matcher
