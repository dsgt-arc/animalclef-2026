"""Dataset loading, DataLoader construction, and metadata split helpers.

Role
----
The single boundary between this package and the upstream
``wildlife_datasets.AnimalCLEF2026`` object. Every task that needs to read
images or iterate metadata goes through the helpers here; tests mock this
module to avoid the full 15k-image dataset.

Flow
----
::

    data_root ──► load_dataset() ──► AnimalCLEF2026 object
                                         │
                                         ▼  .metadata (DataFrame)
              split_by_species() ◄───────┤
                                         │
                                         ▼
              get_species_meta(meta, species, split, limit)
                                         │
                                         ▼
                   sp_meta ──► dataset.get_subset(orig_index)
                                         │
                                         ▼
                              make_loader(subset, ...)
                                         │
                                         ▼
                    feature-extraction / matching loops

Columns of interest on ``metadata``
-----------------------------------
``image_id``, ``identity``, ``path``, ``orientation``, ``dataset``
(species name), ``split`` (``train``/``test``).

``get_species_meta`` attaches two helper columns that downstream tasks rely
on: ``orig_index`` (into the full dataset for ``get_subset``) and
``feat_row`` (into the per-species feature matrix).

Ported from ``users/evan/clef-winner/animalclef-2026-pipeline.py``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class SquarePad:
    """Zero-pad a PIL image to a square by centring on the longer side."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        pad_l = (m - w) // 2
        pad_t = (m - h) // 2
        pad_r = m - w - pad_l
        pad_b = m - h - pad_t
        return T.functional.pad(img, [pad_l, pad_t, pad_r, pad_b], fill=0)


class PathImageDataset(Dataset):
    """Minimal image dataset backed by explicit image paths.

    Paths may be absolute or relative to ``root_dir``. The object mirrors the
    parts of the ``wildlife_datasets`` dataset API that feature extraction uses:
    it exposes a mutable ``transform`` attribute and ``__getitem__`` returns a
    tuple whose first element is the image tensor.
    """

    def __init__(self, paths, root_dir: str = ""):
        self.paths = [str(p) for p in paths]
        self.root_dir = str(root_dir)
        self.transform = None

    def __len__(self) -> int:
        return len(self.paths)

    def _resolve_path(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.root_dir, path)

    def __getitem__(self, idx: int):
        path = self.paths[int(idx)]
        with Image.open(self._resolve_path(path)) as img_in:
            img = img_in.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, path


def make_loader(
    dataset,
    batch_size: int,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    """Build an inference-mode DataLoader with Evan's defaults.

    ``num_workers`` defaults to ``min(8, os.cpu_count())`` and pin_memory
    defaults to whether CUDA is available.

    For tiny inference subsets (common in smoke runs), spawning a large worker
    pool is pure overhead. In that case, fall back to 0 workers unless the
    caller explicitly overrides ``num_workers``.
    """
    if num_workers is None:
        default_workers = min(8, os.cpu_count() or 4)
        try:
            n_items = len(dataset)
        except TypeError:
            n_items = None
        if n_items is not None and n_items <= int(batch_size):
            num_workers = 0
        else:
            num_workers = default_workers
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
    return DataLoader(**kwargs)


@lru_cache(maxsize=None)
def load_dataset(data_root: str, *, load_label: bool = True):
    """Load the AnimalCLEF 2026 dataset object from ``data_root``.

    Thin wrapper around ``wildlife_datasets.datasets.AnimalCLEF2026`` so
    that tests and notebooks can mock this single boundary.

    The cache is process-local, which helps Luigi single-worker smoke runs
    avoid reloading the same metadata repeatedly.
    """
    from wildlife_datasets.datasets import AnimalCLEF2026

    return AnimalCLEF2026(root=data_root, transform=None, load_label=load_label)


def split_by_species(metadata: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Group metadata rows by ``dataset`` column (species name).

    Every row lands in exactly one bucket.
    """
    return {species: group.copy() for species, group in metadata.groupby("dataset")}


def get_species_meta(
    metadata: pd.DataFrame,
    species: str,
    split: str,
    limit: int = 0,
) -> pd.DataFrame:
    """Filter metadata to one species / split, preserving original indices.

    Mirrors Evan's inline ``.reset_index().rename(columns={"index": "orig_index"})``
    pattern so downstream ``get_subset()`` calls can refer back to the full
    dataset indices.

    If ``limit > 0``, keep only the first ``limit`` rows deterministically
    (used by the ``--limit`` smoke-test CLI flag).
    """
    mask = (metadata["dataset"] == species) & (metadata["split"] == split)
    if split == "train":
        mask = mask & metadata["identity"].notna()
    sub = metadata[mask].copy().reset_index().rename(columns={"index": "orig_index"})
    if limit and limit > 0:
        sub = sub.head(int(limit)).copy()
    sub["feat_row"] = np.arange(len(sub))
    return sub


def get_train_test_split(
    metadata: pd.DataFrame,
    species: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train_meta, test_meta)`` for a species.

    Either frame may be empty (e.g. TexasHornedLizards has no train split).
    """
    return (
        get_species_meta(metadata, species, "train"),
        get_species_meta(metadata, species, "test"),
    )
