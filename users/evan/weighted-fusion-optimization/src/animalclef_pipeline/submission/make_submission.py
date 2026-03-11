from __future__ import annotations

from pathlib import Path

import pandas as pd

from .sanity_checks import (
    build_prediction_map,
    find_missing_prediction_ids,
    validate_prediction_frame,
)


def build_prediction_frame(test_df: pd.DataFrame, labels, dataset_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": test_df["image_id"].values,
            "cluster": [f"cluster_{dataset_name}_{int(x)}" for x in labels],
        }
    )


def _stack_prediction_frames(pred_frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not pred_frames:
        return pd.DataFrame(columns=["image_id", "cluster"])
    for frame in pred_frames:
        validate_prediction_frame(frame)
    return pd.concat(pred_frames, ignore_index=True)


def write_submission(
    sample_df: pd.DataFrame,
    pred_frames: list[pd.DataFrame],
    out_path: str | Path,
    missing_cluster_label: str | None = None,
) -> Path:
    pred_df = _stack_prediction_frames(pred_frames)
    pred_map = build_prediction_map(pred_df)

    out = sample_df.copy()
    mapped = out["image_id"].astype(str).map(lambda x: pred_map.get(x))
    missing_ids = find_missing_prediction_ids(out, pred_map)
    if missing_ids:
        if missing_cluster_label is None:
            raise ValueError(
                f"Missing predictions for {len(missing_ids)} image(s). "
                f"Example image_id values: {missing_ids[:10]}"
            )
        mapped = mapped.fillna(missing_cluster_label)

    out["cluster"] = mapped
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path


__all__ = [
    "build_prediction_frame",
    "write_submission",
]
