from typing import Tuple

import torch

from .config import (
    DINOV3_ALIASES,
    GLOBAL_EXTRACTORS,
    GLOBAL_SIMILARITIES,
    LOCAL_EXTRACTORS,
    LOCAL_SIMILARITIES,
    MEGADESC_ALIASES,
)


def canonical_extractor(name: str) -> str:
    """Canonicalize extractor names (aliases, case)."""
    name = (name or "").strip()
    key = name.lower()
    # Apply MegaDescriptor aliases first
    key = MEGADESC_ALIASES.get(key, key)
    # Then apply DINOv3 aliases
    key = DINOV3_ALIASES.get(key, key)
    return key


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def classify_extractor_similarity(extractor: str, similarity: str) -> Tuple[bool, bool, bool, bool]:
    e = canonical_extractor(extractor)
    s = (similarity or "").strip().lower()
    is_global_extractor = e in GLOBAL_EXTRACTORS
    is_local_extractor = e in LOCAL_EXTRACTORS
    is_global_similarity = s in GLOBAL_SIMILARITIES
    is_local_similarity = s in LOCAL_SIMILARITIES
    return is_global_extractor, is_local_extractor, is_global_similarity, is_local_similarity
