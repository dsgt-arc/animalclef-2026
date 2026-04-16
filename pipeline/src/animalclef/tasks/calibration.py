"""Pair-model training, per-species isotonic calibration, and pair-df builders.

Ported 1:1 from Evan's script. Pure-logic helpers here are covered by unit
tests; the Luigi ``FitPairModel`` / ``ScorePairs`` tasks are Phase B stubs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split


from .base import BaseTask


SEED = 42

PAIR_MODEL_PARAMS = dict(
    objective="binary",
    n_estimators=250,
    learning_rate=0.06,
    num_leaves=63,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=0.5,
    is_unbalance=True,
    n_jobs=-1,
    random_state=SEED,
)

# Metadata / bookkeeping columns that should never be fed to the pair model.
NON_FEATURE_COLS = {"i", "j", "label", "train_identity", "component"}


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Return numeric feature columns, excluding metadata / label columns."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def ensure_feature_cols(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Add any missing columns (filled with 0.0) so ``df`` matches schema."""
    out = df.copy()
    for c in feature_cols:
        if c not in out.columns:
            out[c] = 0.0
    return out


def safe_train_calib_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split on ``label`` column with graceful fallbacks.

    If the frame is too small (fewer than 10 rows, fewer than 2 label classes,
    or the minority class has fewer than 2 members) the whole frame becomes
    the training split and the calibration split is empty.
    """
    df = df.fillna(0.0).reset_index(drop=True)
    if len(df) < 10 or df["label"].nunique() < 2:
        return df, pd.DataFrame(columns=df.columns)
    vc = df["label"].value_counts()
    if vc.min() < 2:
        return df, pd.DataFrame(columns=df.columns)
    train_df, calib_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=SEED
    )
    return train_df.reset_index(drop=True), calib_df.reset_index(drop=True)


def orientation_features(a: Any, b: Any) -> Tuple[int, int]:
    """Compare two orientation strings.

    Returns ``(same, missing)`` where ``same`` is 1 if both orientations agree
    and ``missing`` is 1 if either is NaN.
    """
    if pd.isna(a) or pd.isna(b):
        return 0, 1
    return int(str(a) == str(b)), 0


def common_neighbor_count(i: int, j: int, nbrs: List[set]) -> int:
    return len(nbrs[i].intersection(nbrs[j]))


def build_pair_df(
    left_meta: pd.DataFrame,
    right_meta: pd.DataFrame,
    pairs: List[Tuple[int, int, float, int]],
    local_store,
    neighbor_sets: Optional[List[set]] = None,
    symmetric: bool = False,
    with_label: bool = False,
) -> pd.DataFrame:
    """Build per-pair feature rows (global sim + orientation + local matching).

    ``local_store`` must quack like ``LocalFeatureStore`` with a
    ``summarize_pair(path_a, path_b) -> dict`` method.
    """
    rows: List[Dict[str, Any]] = []
    if len(pairs) == 0:
        return pd.DataFrame(rows)

    for i, j, sim_global, rank_ij in pairs:
        row_i = left_meta.iloc[i]
        row_j = right_meta.iloc[j]

        orient_same, orient_missing = orientation_features(
            row_i.get("orientation", np.nan),
            row_j.get("orientation", np.nan),
        )

        feats: Dict[str, Any] = {
            "i": i,
            "j": j,
            "sim_global": float(sim_global),
            "rank_ij": int(rank_ij),
            "orient_same": orient_same,
            "orient_missing": orient_missing,
        }

        if symmetric and neighbor_sets is not None:
            feats["mutual_topk"] = int(
                (j in neighbor_sets[i]) and (i in neighbor_sets[j])
            )
            feats["common_nbrs"] = int(common_neighbor_count(i, j, neighbor_sets))
        else:
            feats["mutual_topk"] = 0
            feats["common_nbrs"] = 0

        feats.update(local_store.summarize_pair(row_i["path"], row_j["path"]))

        if with_label:
            feats["label"] = int(row_i["identity"] == row_j["identity"])

        rows.append(feats)
    return pd.DataFrame(rows)


def fit_pair_model_with_species_calibration(
    pair_dfs_by_species: Dict[str, pd.DataFrame],
):
    """Train pooled LightGBM + fit per-species isotonic calibrators.

    Returns ``(model, global_iso, species_iso, feature_cols)``.
    ``species_iso`` falls back to ``global_iso`` for any species whose
    calibration split has <2 label classes.
    """
    import lightgbm as lgb

    available = {
        species: df.fillna(0.0).reset_index(drop=True)
        for species, df in pair_dfs_by_species.items()
        if len(df)
    }
    if not available:
        raise RuntimeError(
            "No labeled train pairs were created. Cannot train pair model."
        )

    feature_cols = get_feature_cols(
        pd.concat(list(available.values()), ignore_index=True)
    )

    pooled_train_parts: List[pd.DataFrame] = []
    pooled_calib_parts: List[pd.DataFrame] = []
    per_species_calib: Dict[str, pd.DataFrame] = {}

    for species, sp_df in available.items():
        tr_df, ca_df = safe_train_calib_split(sp_df, test_size=0.20)
        pooled_train_parts.append(tr_df)
        if len(ca_df):
            pooled_calib_parts.append(ca_df)
            per_species_calib[species] = ca_df

    pooled_train_df = pd.concat(pooled_train_parts, ignore_index=True)
    model = lgb.LGBMClassifier(**PAIR_MODEL_PARAMS)
    model.fit(pooled_train_df[feature_cols], pooled_train_df["label"])

    global_iso = IsotonicRegression(out_of_bounds="clip")
    if len(pooled_calib_parts):
        pooled_calib_df = pd.concat(pooled_calib_parts, ignore_index=True)
        pooled_raw = model.predict_proba(pooled_calib_df[feature_cols])[:, 1]
        if pooled_calib_df["label"].nunique() >= 2:
            global_iso.fit(pooled_raw, pooled_calib_df["label"].values)
        else:
            global_iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    else:
        global_iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    species_iso: Dict[str, IsotonicRegression] = {}
    for species, ca_df in per_species_calib.items():
        if ca_df["label"].nunique() < 2:
            species_iso[species] = global_iso
            continue
        raw = model.predict_proba(ca_df[feature_cols])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw, ca_df["label"].values)
        species_iso[species] = iso

    for species in available:
        species_iso.setdefault(species, global_iso)

    return model, global_iso, species_iso, feature_cols


def predict_pair_prob(
    model, iso, df: pd.DataFrame, feature_cols: List[str]
) -> pd.DataFrame:
    """Score ``df`` and append ``p_same`` column via ``model`` + isotonic ``iso``.

    Missing feature columns are auto-filled with zeros.
    """
    out = ensure_feature_cols(df, feature_cols)
    if len(out) == 0:
        out["p_same"] = pd.Series(dtype=np.float32)
        return out
    raw = model.predict_proba(out[feature_cols].fillna(0.0))[:, 1]
    out["p_same"] = iso.transform(raw)
    return out


# ---------------------------------------------------------------------------
# Luigi tasks (Phase B stubs).
# ---------------------------------------------------------------------------


class FitPairModel(BaseTask):
    """Train pooled pair model + per-species calibrators.

    Phase B: collects labeled train pairs across all species with training
    data, calls ``fit_pair_model_with_species_calibration``, and writes
    ``calibration/pair_model.pkl`` + ``calibration/iso_map.pkl``.
    """

    def output(self):
        return {
            "model": self.output_path("calibration", "pair_model.pkl"),
            "iso_map": self.output_path("calibration", "iso_map.pkl"),
        }

    def run(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "FitPairModel.run() will be implemented in Phase B. "
            "See openspec/changes/promote-pipeline-package/tasks.md section 7."
        )


class ScorePairs(BaseTask):
    """Score test-test and test-train pairs with the fitted pair model.

    Phase B: will write ``calibration/scored_pairs.parquet`` keyed on
    ``(i, j, species_collection)``.
    """

    def output(self):
        return self.output_path("calibration", "scored_pairs.parquet")

    def run(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "ScorePairs.run() will be implemented in Phase B. "
            "See openspec/changes/promote-pipeline-package/tasks.md section 7."
        )
