from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def build_failure_case_bundle(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    true_col: str = "identity",
    pred_col: str = "pred_cluster",
    image_id_col: str = "image_id",
    top_k: int = 100,
) -> pd.DataFrame:
    if len(meta_df) != len(y_true) or len(meta_df) != len(y_pred):
        raise ValueError(
            f"meta_df, y_true, y_pred length mismatch: {len(meta_df)} vs {len(y_true)} vs {len(y_pred)}"
        )
    if len(meta_df) > 5000:
        warnings.warn(
            "build_failure_case_bundle called with n > 5000; failure-case diagnostics may be slow.",
            stacklevel=2,
        )

    work = meta_df.copy()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    work[true_col] = y_true
    work[pred_col] = y_pred

    # Clustering labels are permutation-invariant. Mark errors via pairwise
    # co-association disagreement (splits + merges), not raw label equality.
    # For each sample i: split_err = true_size[t_i] - joint_size[(t_i, p_i)]
    #                     merge_err = pred_size[p_i] - joint_size[(t_i, p_i)]
    true_sizes_per_row = (
        work.groupby(true_col, dropna=False)[true_col]
        .transform("size")
        .to_numpy(dtype=np.int64)
    )
    pred_sizes_per_row = (
        work.groupby(pred_col, dropna=False)[pred_col]
        .transform("size")
        .to_numpy(dtype=np.int64)
    )
    joint_sizes_per_row = (
        work.groupby([true_col, pred_col], dropna=False)[pred_col]
        .transform("size")
        .to_numpy(dtype=np.int64)
    )
    joint_counts = (
        work.groupby([pred_col, true_col], dropna=False)
        .size()
        .rename("joint_count")
        .reset_index()
    )
    pred_totals = joint_counts.groupby(pred_col, dropna=False)["joint_count"].sum()
    pred_majority = joint_counts.groupby(pred_col, dropna=False)["joint_count"].max()
    pred_purity = (pred_majority / np.maximum(1, pred_totals)).rename("pred_purity")
    work["true_cluster_size"] = true_sizes_per_row
    work["pred_cluster_size"] = pred_sizes_per_row
    work = work.join(pred_purity, on=pred_col)
    split_err = true_sizes_per_row - joint_sizes_per_row
    merge_err = pred_sizes_per_row - joint_sizes_per_row
    work["split_error_count"] = split_err
    work["merge_error_count"] = merge_err
    work["pair_disagreement_count"] = split_err + merge_err

    is_error = work["pair_disagreement_count"] > 0
    bundle = work.loc[is_error].copy()
    bundle = bundle.sort_values(
        by=["pair_disagreement_count", "pred_purity", "pred_cluster_size", "true_cluster_size"],
        ascending=[False, True, False, False],
    )

    cols = [
        c
        for c in [
            image_id_col,
            true_col,
            pred_col,
            "pair_disagreement_count",
            "split_error_count",
            "merge_error_count",
            "pred_purity",
            "true_cluster_size",
            "pred_cluster_size",
        ]
        if c in bundle.columns
    ]
    if not cols:
        return bundle.head(top_k)
    return bundle.loc[:, cols].head(top_k)


def summarize_failure_cases(bundle: pd.DataFrame) -> dict[str, float]:
    if bundle.empty:
        return {
            "n_failure_rows": 0.0,
            "mean_pred_purity": 0.0,
            "mean_true_cluster_size": 0.0,
            "mean_pred_cluster_size": 0.0,
        }
    return {
        "n_failure_rows": float(len(bundle)),
        "mean_pred_purity": float(bundle["pred_purity"].mean()) if "pred_purity" in bundle else 0.0,
        "mean_true_cluster_size": (
            float(bundle["true_cluster_size"].mean()) if "true_cluster_size" in bundle else 0.0
        ),
        "mean_pred_cluster_size": (
            float(bundle["pred_cluster_size"].mean()) if "pred_cluster_size" in bundle else 0.0
        ),
    }


__all__ = [
    "build_failure_case_bundle",
    "summarize_failure_cases",
]
