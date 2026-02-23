from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_prediction_frame(test_df: pd.DataFrame, labels, dataset_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": test_df["image_id"].values,
            "cluster": [f"cluster_{dataset_name}_{int(x)}" for x in labels],
        }
    )


def write_submission(
    sample_df: pd.DataFrame,
    pred_frames: list[pd.DataFrame],
    out_path: str | Path,
    missing_cluster_label: str | None = None,
) -> Path:
    pred_df = pd.concat(pred_frames, ignore_index=True)
    if pred_df["image_id"].duplicated().any():
        dup_ids = pred_df.loc[pred_df["image_id"].duplicated(), "image_id"].head(10).tolist()
        raise ValueError(f"Duplicate predictions for image_id values: {dup_ids}")

    pred_map = dict(zip(pred_df["image_id"].astype(str).values, pred_df["cluster"].values, strict=False))
    out = sample_df.copy()
    mapped = out["image_id"].astype(str).map(lambda x: pred_map.get(x))
    missing_mask = mapped.isna()
    if missing_mask.any():
        missing_count = int(missing_mask.sum())
        if missing_cluster_label is None:
            example_ids = out.loc[missing_mask, "image_id"].head(10).tolist()
            raise ValueError(
                f"Missing predictions for {missing_count} image(s). "
                f"Example image_id values: {example_ids}"
            )
        mapped = mapped.fillna(missing_cluster_label)

    out["cluster"] = mapped
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path
