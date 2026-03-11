from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IdentityGroupedFold:
    n_splits: int
    fold_index: int
    train_dev_df: pd.DataFrame
    val_df: pd.DataFrame
    train_dev_identities: tuple[str, ...]
    val_identities: tuple[str, ...]

    @property
    def train_dev_identity_count(self) -> int:
        return len(self.train_dev_identities)

    @property
    def val_identity_count(self) -> int:
        return len(self.val_identities)


def build_identity_grouped_kfold_split(
    labeled_df: pd.DataFrame,
    n_splits: int = 5,
    fold_index: int = 0,
    seed: int = 42,
    group_col: str = "identity",
) -> IdentityGroupedFold:
    if group_col not in labeled_df.columns:
        raise KeyError(f"Column '{group_col}' not found in labeled_df")

    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if fold_index < 0 or fold_index >= n_splits:
        raise ValueError(f"fold_index must be in [0, {n_splits - 1}], got {fold_index}")

    df = labeled_df.dropna(subset=[group_col]).copy()
    if df.empty:
        return IdentityGroupedFold(
            n_splits=n_splits,
            fold_index=fold_index,
            train_dev_df=df.copy(),
            val_df=df.copy(),
            train_dev_identities=(),
            val_identities=(),
        )

    unique_ids = df[group_col].astype(str).unique()
    if len(unique_ids) < n_splits:
        raise ValueError(
            f"Not enough identities for {n_splits}-fold CV: "
            f"{len(unique_ids)} unique IDs in '{group_col}'"
        )

    # Identity-grouped K-fold: split unique identities, then map rows by identity.
    rng = np.random.default_rng(seed)
    shuffled_ids = unique_ids[rng.permutation(len(unique_ids))]
    id_folds = np.array_split(shuffled_ids, n_splits)
    val_ids = id_folds[fold_index]
    val_id_set = set(val_ids.tolist())

    row_ids = df[group_col].astype(str)
    val_mask = row_ids.isin(val_id_set)
    val_df = df[val_mask].copy().reset_index(drop=True)
    train_dev_df = df[~val_mask].copy().reset_index(drop=True)

    train_ids = tuple(sorted(train_dev_df[group_col].astype(str).unique().tolist()))
    val_ids_sorted = tuple(sorted(val_df[group_col].astype(str).unique().tolist()))
    overlap = set(train_ids).intersection(val_ids_sorted)
    if overlap:
        raise RuntimeError(
            f"Identity leakage between train/dev and validation folds: {sorted(overlap)[:5]}"
        )

    return IdentityGroupedFold(
        n_splits=n_splits,
        fold_index=fold_index,
        train_dev_df=train_dev_df,
        val_df=val_df,
        train_dev_identities=train_ids,
        val_identities=val_ids_sorted,
    )


def limit_per_identity(df: pd.DataFrame, max_per_id: int, seed: int) -> pd.DataFrame:
    if df.empty:
        return df
    rng = np.random.default_rng(seed)
    blocks = []
    for _, group in df.groupby("identity", sort=False):
        if len(group) <= max_per_id:
            blocks.append(group)
            continue
        blocks.append(group.sample(n=max_per_id, random_state=int(rng.integers(1_000_000))))
    out = pd.concat(blocks, axis=0)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _keep_identities_with_min_images(df: pd.DataFrame, min_images: int = 2) -> pd.DataFrame:
    if df.empty:
        return df
    if min_images <= 1:
        return df.copy()
    counts = df["identity"].value_counts()
    keep_ids = counts[counts >= int(min_images)].index
    return df[df["identity"].isin(keep_ids)].copy()


def make_calibration_subset(
    train_df: pd.DataFrame,
    max_per_id: int,
    max_total: int,
    seed: int,
    min_images_per_identity: int = 2,
) -> pd.DataFrame:
    labeled = train_df.dropna(subset=["identity"]).copy()
    if labeled.empty:
        return labeled
    labeled = _keep_identities_with_min_images(labeled, min_images=min_images_per_identity)
    labeled = limit_per_identity(labeled, max_per_id=max_per_id, seed=seed)
    if max_total > 0 and len(labeled) > max_total:
        labeled = labeled.sample(n=max_total, random_state=seed).reset_index(drop=True)
    labeled = _keep_identities_with_min_images(labeled, min_images=min_images_per_identity)
    return labeled


def make_validation_subset(
    train_df: pd.DataFrame,
    excluded_image_ids: set[object],
    max_per_id: int,
    max_total: int,
    seed: int,
    min_images_per_identity: int = 2,
) -> pd.DataFrame:
    labeled = train_df.dropna(subset=["identity"]).copy()
    if excluded_image_ids:
        labeled = labeled[~labeled["image_id"].isin(excluded_image_ids)]
    if labeled.empty:
        return labeled
    labeled = _keep_identities_with_min_images(labeled, min_images=min_images_per_identity)
    if labeled.empty:
        return labeled
    labeled = limit_per_identity(labeled, max_per_id=max_per_id, seed=seed)
    if max_total > 0 and len(labeled) > max_total:
        labeled = labeled.sample(n=max_total, random_state=seed).reset_index(drop=True)
    labeled = _keep_identities_with_min_images(labeled, min_images=min_images_per_identity)
    return labeled
