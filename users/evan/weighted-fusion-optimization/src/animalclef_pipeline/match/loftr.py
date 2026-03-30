from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .lightglue import build_wildlife_counts_collector


def build_wildlife_loftr_matcher(
    *,
    device: str,
    batch_size: int,
    num_workers: int,
    count_thresholds: Sequence[float],
    confidence_features: Sequence[str] | None = None,
    pretrained: str = "outdoor",
    init_threshold: float = 0.2,
    apply_fine: bool = False,
    collector: Any | None = None,
) -> Any:
    from wildlife_tools.similarity import MatchLOFTR

    effective_collector = collector or build_wildlife_counts_collector(
        count_thresholds,
        confidence_features=confidence_features,
    )
    return MatchLOFTR(
        pretrained=str(pretrained),
        init_threshold=float(init_threshold),
        apply_fine=bool(apply_fine),
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        collector=effective_collector,
        device=str(device),
    )


def build_kornia_loftr_matcher(
    *,
    device: str,
    pretrained: str = "outdoor",
) -> Any:
    import kornia.feature as KF

    matcher = KF.LoFTR(pretrained=str(pretrained))
    if hasattr(matcher, "to"):
        matcher = matcher.to(device)
    if hasattr(matcher, "eval"):
        matcher = matcher.eval()
    return matcher
