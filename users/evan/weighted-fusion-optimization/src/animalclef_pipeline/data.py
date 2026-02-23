from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    name: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def load_competition_metadata(root_dir: str) -> tuple[object, pd.DataFrame, pd.DataFrame]:
    from wildlife_datasets.datasets import AnimalCLEF2026

    ds = AnimalCLEF2026(root=root_dir)
    meta = ds.metadata.copy()
    sample_path = Path(root_dir) / "sample_submission.csv"
    sample = pd.read_csv(sample_path)
    return ds, meta, sample


def list_dataset_bundles(meta: pd.DataFrame, include: Iterable[str] | None = None) -> list[DatasetBundle]:
    all_names = sorted(meta["dataset"].unique().tolist())
    if include:
        include_set = set(include)
        names = [x for x in all_names if x in include_set]
    else:
        names = all_names

    bundles: list[DatasetBundle] = []
    for name in names:
        train_df = meta[(meta["split"] == "train") & (meta["dataset"] == name)].copy()
        test_df = meta[(meta["split"] == "test") & (meta["dataset"] == name)].copy()
        bundles.append(DatasetBundle(name=name, train_df=train_df, test_df=test_df))
    return bundles


def make_image_dataset(
    metadata: pd.DataFrame,
    root: str,
    transform,
    load_label: bool = True,
):
    from wildlife_tools.data import ImageDataset

    return ImageDataset(
        metadata=metadata,
        root=root,
        transform=transform,
        col_path="path",
        col_label="identity",
        load_label=load_label,
    )


def limit_per_identity(df: pd.DataFrame, max_per_id: int, seed: int) -> pd.DataFrame:
    if df.empty:
        return df
    rng = np.random.default_rng(seed)
    blocks = []
    for _, g in df.groupby("identity", sort=False):
        if len(g) <= max_per_id:
            blocks.append(g)
        else:
            blocks.append(g.sample(n=max_per_id, random_state=int(rng.integers(1_000_000))))
    out = pd.concat(blocks, axis=0)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _keep_identities_with_min_images(df: pd.DataFrame, min_images: int = 2) -> pd.DataFrame:
    if df.empty:
        return df
    counts = df["identity"].value_counts()
    keep_ids = counts[counts >= int(min_images)].index
    return df[df["identity"].isin(keep_ids)].copy()


def make_calibration_subset(train_df: pd.DataFrame, max_per_id: int, max_total: int, seed: int) -> pd.DataFrame:
    labeled = train_df.dropna(subset=["identity"]).copy()
    if labeled.empty:
        return labeled
    labeled = _keep_identities_with_min_images(labeled, min_images=2)
    labeled = limit_per_identity(labeled, max_per_id=max_per_id, seed=seed)
    if len(labeled) > max_total:
        labeled = labeled.sample(n=max_total, random_state=seed).reset_index(drop=True)
    labeled = _keep_identities_with_min_images(labeled, min_images=2)
    return labeled


def make_validation_subset(
    train_df: pd.DataFrame,
    excluded_image_ids: set[object],
    max_per_id: int,
    max_total: int,
    seed: int,
) -> pd.DataFrame:
    labeled = train_df.dropna(subset=["identity"]).copy()
    if excluded_image_ids:
        labeled = labeled[~labeled["image_id"].isin(excluded_image_ids)]
    if labeled.empty:
        return labeled
    labeled = _keep_identities_with_min_images(labeled, min_images=2)
    if labeled.empty:
        return labeled
    labeled = limit_per_identity(labeled, max_per_id=max_per_id, seed=seed)
    if len(labeled) > max_total:
        labeled = labeled.sample(n=max_total, random_state=seed).reset_index(drop=True)
    labeled = _keep_identities_with_min_images(labeled, min_images=2)
    return labeled
