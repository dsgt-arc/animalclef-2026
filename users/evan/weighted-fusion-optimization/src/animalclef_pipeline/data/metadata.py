from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_METADATA_COLUMNS = ("dataset", "split", "path", "image_id")
OPTIONAL_METADATA_COLUMNS = ("identity",)
ALLOWED_SPLITS = {"train", "test"}


@dataclass
class DatasetBundle:
    name: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def validate_metadata_frame(meta: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in REQUIRED_METADATA_COLUMNS if col not in meta.columns]
    if missing:
        raise ValueError(f"metadata is missing required columns: {missing}")

    out = meta.copy()
    if "identity" not in out.columns:
        out["identity"] = pd.NA

    bad_splits = sorted(set(out["split"].dropna().astype(str).unique()) - ALLOWED_SPLITS)
    if bad_splits:
        raise ValueError(
            f"metadata has unsupported split values: {bad_splits}. "
            f"Expected subset of {sorted(ALLOWED_SPLITS)}"
        )
    return out


def read_metadata_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    meta = pd.read_csv(csv_path)
    return validate_metadata_frame(meta)


def load_competition_metadata(root_dir: str) -> tuple[object, pd.DataFrame, pd.DataFrame]:
    from wildlife_datasets.datasets import AnimalCLEF2026

    ds = AnimalCLEF2026(root=root_dir)
    meta = validate_metadata_frame(ds.metadata.copy())
    sample = pd.read_csv(Path(root_dir) / "sample_submission.csv")
    return ds, meta, sample


def list_dataset_bundles(meta: pd.DataFrame, include: Iterable[str] | None = None) -> list[DatasetBundle]:
    all_names = sorted(meta["dataset"].astype(str).unique().tolist())
    if include:
        include_set = set(include)
        names = [name for name in all_names if name in include_set]
    else:
        names = all_names

    bundles: list[DatasetBundle] = []
    for name in names:
        train_df = meta[(meta["split"] == "train") & (meta["dataset"] == name)].copy()
        test_df = meta[(meta["split"] == "test") & (meta["dataset"] == name)].copy()
        bundles.append(DatasetBundle(name=name, train_df=train_df, test_df=test_df))
    return bundles
