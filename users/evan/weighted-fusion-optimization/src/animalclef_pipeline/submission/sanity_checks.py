from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


REQUIRED_COLUMNS = ("image_id", "cluster")


def validate_prediction_frame(pred_df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in pred_df.columns]
    if missing:
        raise ValueError(f"Prediction frame missing required columns: {missing}")


def assert_no_duplicate_image_ids(pred_df: pd.DataFrame) -> None:
    if pred_df["image_id"].duplicated().any():
        dup_ids = pred_df.loc[pred_df["image_id"].duplicated(), "image_id"].head(10).tolist()
        raise ValueError(f"Duplicate predictions for image_id values: {dup_ids}")


def build_prediction_map(pred_df: pd.DataFrame) -> dict[str, str]:
    validate_prediction_frame(pred_df)
    assert_no_duplicate_image_ids(pred_df)
    return dict(zip(pred_df["image_id"].astype(str).values, pred_df["cluster"].astype(str).values))


def find_missing_prediction_ids(sample_df: pd.DataFrame, pred_map: Mapping[str, str]) -> list[str]:
    image_ids = sample_df["image_id"].astype(str).values
    missing = [img_id for img_id in image_ids if img_id not in pred_map]
    return missing


__all__ = [
    "REQUIRED_COLUMNS",
    "validate_prediction_frame",
    "assert_no_duplicate_image_ids",
    "build_prediction_map",
    "find_missing_prediction_ids",
]
