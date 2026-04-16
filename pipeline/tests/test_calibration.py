"""Tests for calibration pure-logic helpers (no GPU, no LightGBM)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from animalclef.tasks.calibration import (
    NON_FEATURE_COLS,
    ensure_feature_cols,
    get_feature_cols,
    orientation_features,
    predict_pair_prob,
    safe_train_calib_split,
)


def test_get_feature_cols_excludes_metadata(tiny_pair_df):
    cols = get_feature_cols(tiny_pair_df)
    for excluded in NON_FEATURE_COLS:
        assert excluded not in cols
    assert "sim_global" in cols
    assert "p_same" in cols  # p_same is a feature on retrieval pairs


def test_ensure_feature_cols_fills_missing():
    df = pd.DataFrame({"sim_global": [0.5, 0.6]})
    out = ensure_feature_cols(df, ["sim_global", "mutual_topk", "orient_same"])
    assert list(out.columns) == ["sim_global", "mutual_topk", "orient_same"]
    assert (out["mutual_topk"] == 0.0).all()
    assert (out["orient_same"] == 0.0).all()


def test_orientation_features_same():
    assert orientation_features("left", "left") == (1, 0)


def test_orientation_features_different():
    assert orientation_features("left", "right") == (0, 0)


def test_orientation_features_missing():
    assert orientation_features(np.nan, "left") == (0, 1)
    assert orientation_features("left", np.nan) == (0, 1)
    assert orientation_features(np.nan, np.nan) == (0, 1)


class TestSafeTrainCalibSplit:
    def _make(self, n_per_class: int) -> pd.DataFrame:
        labels = [0] * n_per_class + [1] * n_per_class
        return pd.DataFrame(
            {"sim_global": np.arange(2 * n_per_class, dtype=float), "label": labels}
        )

    def test_returns_stratified_split(self):
        df = self._make(20)
        train, calib = safe_train_calib_split(df, test_size=0.2)
        assert len(calib) == pytest.approx(8, abs=1)
        assert train["label"].nunique() == 2
        assert calib["label"].nunique() == 2

    def test_too_small_returns_empty_calib(self):
        df = self._make(2)  # only 4 rows < 10 threshold
        train, calib = safe_train_calib_split(df)
        assert len(train) == 4
        assert len(calib) == 0

    def test_single_class_returns_empty_calib(self):
        df = pd.DataFrame({"sim_global": range(20), "label": [1] * 20})
        train, calib = safe_train_calib_split(df)
        assert len(calib) == 0

    def test_minority_class_too_small_returns_empty_calib(self):
        labels = [0] * 19 + [1]  # minority class has 1 member
        df = pd.DataFrame({"sim_global": range(20), "label": labels})
        train, calib = safe_train_calib_split(df)
        assert len(calib) == 0


class TestPredictPairProb:
    def test_empty_df_gets_p_same_column(self):
        class _DummyModel:
            def predict_proba(self, X):
                return np.empty((0, 2))

        class _DummyIso:
            def transform(self, x):
                return x

        df = pd.DataFrame(columns=["sim_global"])
        out = predict_pair_prob(_DummyModel(), _DummyIso(), df, ["sim_global"])
        assert "p_same" in out.columns
        assert len(out) == 0

    def test_nonempty_scores_in_0_1(self):
        class _DummyModel:
            def predict_proba(self, X):
                # two-column output; col 1 is the positive prob
                n = len(X)
                return np.stack([np.full(n, 0.25), np.full(n, 0.75)], axis=1)

        class _DummyIso:
            def transform(self, x):
                return np.clip(x, 0.0, 1.0)

        df = pd.DataFrame({"sim_global": [0.5, 0.6, 0.7]})
        out = predict_pair_prob(_DummyModel(), _DummyIso(), df, ["sim_global"])
        assert "p_same" in out.columns
        assert ((out["p_same"] >= 0.0) & (out["p_same"] <= 1.0)).all()
