from __future__ import annotations

import re
from typing import Type

from wildlife_datasets import datasets as wds


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


_ALIASES = {
    "gzgc": "giraffezebraid",
    "giraffezebra": "giraffezebraid",
    "giraffezebraid": "giraffezebraid",
    "whaleshark": "whalesharkid",
    "whalesharkid": "whalesharkid",
}

_DISABLED = {
    "seaturtle",
    "sea_turtle",
    "seaturtleheads",
    "seaturtleidheads",
}


def resolve_dataset_class(name: str) -> Type:
    if not name or not str(name).strip():
        raise ValueError("dataset name is empty")

    normalized = _norm(name)
    if normalized in _DISABLED:
        raise ValueError(
            "SeaTurtleIDHeads is not supported. "
            "Use GiraffeZebraID (gzgc) or WhaleSharkID (whaleshark)."
        )

    key = _ALIASES.get(normalized, normalized)

    names_all = getattr(wds, "names_all", None)
    if names_all:
        for cls in names_all:
            if _norm(getattr(cls, "__name__", "")) == key:
                return cls

    for attr in dir(wds):
        obj = getattr(wds, attr)
        if _norm(getattr(obj, "__name__", "")) == key:
            return obj

    raise ValueError(
        f"Unknown dataset: {name!r}. "
        "Try an official class name like 'GiraffeZebraID' or 'WhaleSharkID'."
    )


def canonical_dataset_name(name: str) -> str:
    return resolve_dataset_class(name).__name__


def dataset_slug(name: str) -> str:
    return _norm(canonical_dataset_name(name))
