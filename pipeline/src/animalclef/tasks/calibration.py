"""Pair-model training, per-species isotonic calibration, and pair-df builders.

Stages 4a (``FitPairModel``, global) and 4b (``ScorePairs``, per-species).
Turns the raw per-pair match features into a calibrated ``p_same``
probability the clustering stage can threshold on.

::

    FitPairModel  (once, global)
      │
      ├── for sp in SPECIES_WITH_TRAIN:
      │       ExtractGlobalFeatures(sp, train)
      │             │
      │             ▼  topk_search_gpu (train-train)
      │       mine positive + negative pairs
      │             │
      │             ▼  LocalFeatureStore.summarize_pair
      │       build_pair_df(with_label=True)
      │
      ▼
    fit_pair_model_with_species_calibration
      │
      ├── pooled LightGBM (PAIR_MODEL_PARAMS)
      ├── global IsotonicRegression (pooled calib split)
      └── per-species IsotonicRegression (species calib split;
          falls back to global if <2 classes)
      │
      ▼
    {artifact_root}/pair_model/{pair_model.pkl, iso_map.pkl}


    ScorePairs  (per species)
      │
      ├── RunLocalMatching         ──► matching/pairs.parquet
      ├── FitPairModel              ──► pair_model.pkl, iso_map.pkl
      │
      ▼
    predict_pair_prob(model, species_iso, pair_df, feature_cols)
      │
      ▼
    {species}/calibration/scored_pairs.parquet
    (adds ``p_same`` column; consumed by ClusterSpecies)

Feature contract
----------------
:func:`get_feature_cols` excludes ``{i, j, label, train_identity,
component}`` and uses everything else. New pair features (from
``matching.py`` branches) are picked up automatically as long as they are
numeric.

Adding a pair feature
---------------------
Add it to :func:`build_pair_df` (or the ``LocalFeatureStore.summarize_pair``
output) and add a unit test in ``tests/test_calibration.py``. Nothing else
needs wiring.
"""

from __future__ import annotations

import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import luigi
import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

from ..data import get_species_meta, load_dataset
from ..timing import timed_event
from .base import BaseTask, SPECIES_WITH_TRAIN, _load_yaml_cached, atomic_write_path
from .features import ExtractGlobalFeatures
from .matching import (
    CanonicalViewSelectingStore,
    LocalFeatureStore,
    RunLocalMatching,
    build_canonical_view_path_map_from_manifest,
    build_path_map_from_manifest,
)
from .preprocessing import PreprocessSplitImages, has_canonical_uv_step
from .retrieval import build_neighbor_sets, topk_search_gpu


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


class FitPairModel(luigi.Task):
    """Global: train one pooled pair model + per-species isotonic calibrators.

    Collects labeled train pairs across every species that has a labeled train
    split (see :data:`SPECIES_WITH_TRAIN`), mines positive + negative pairs
    from train-train kNN, runs local matching on each, trains pooled LightGBM,
    and fits per-species isotonic calibrators.

    Writes ``{artifact_root}/pair_model/{pair_model.pkl,iso_map.pkl}``.
    ``iso_map.pkl`` contains ``{"global": iso, "species": {name: iso},
    "feature_cols": [...]}``.
    """

    data_root = luigi.Parameter()
    artifact_root = luigi.Parameter(default="artifacts")
    config_path = luigi.Parameter(default="")
    limit = luigi.IntParameter(default=0)

    resources = {"gpu": 1}

    def requires(self):
        cfg_loader = self._load_species_cfgs()
        reqs: Dict[str, Any] = {}
        for sp in SPECIES_WITH_TRAIN:
            cfg = cfg_loader.get(sp, {})
            backbone = str(cfg.get("model_type", "miewid"))
            reqs[sp] = ExtractGlobalFeatures(
                species=sp,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
                backbone=backbone,
                split="train",
            )
            if has_canonical_uv_step(cfg):
                # When canonical UV is configured, local matching needs the
                # train-split manifest for its canonical_uv_path column.
                reqs[f"{sp}__preprocess_train"] = PreprocessSplitImages(
                    species=sp,
                    data_root=self.data_root,
                    artifact_root=self.artifact_root,
                    config_path=self.config_path,
                    limit=self.limit,
                    split="train",
                )
        return reqs

    def output(self):
        base = os.path.join(str(self.artifact_root), "pair_model")
        return {
            "model": luigi.LocalTarget(os.path.join(base, "pair_model.pkl")),
            "iso_map": luigi.LocalTarget(os.path.join(base, "iso_map.pkl")),
        }

    def _load_species_cfgs(self) -> Dict[str, Dict[str, Any]]:
        if not self.config_path:
            return {sp: {} for sp in SPECIES_WITH_TRAIN}
        raw = _load_yaml_cached(os.path.abspath(str(self.config_path)))
        defaults = raw.get("defaults", {}) or {}
        species_cfgs = raw.get("species", {}) or {}
        return {
            sp: {**defaults, **(species_cfgs.get(sp, {}) or {})}
            for sp in SPECIES_WITH_TRAIN
        }

    def run(self):
        cfgs = self._load_species_cfgs()
        reqs = self.requires()
        dataset = load_dataset(str(self.data_root))
        meta = dataset.metadata
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_pair_dfs: Dict[str, pd.DataFrame] = {}

        for sp in SPECIES_WITH_TRAIN:
            cfg = cfgs.get(sp, {})
            train_pair_topk = int(cfg.get("train_pair_topk", 0))
            if train_pair_topk <= 0:
                continue

            sp_train = get_species_meta(meta, sp, "train", limit=int(self.limit))
            if len(sp_train) < 2:
                continue

            payload = torch.load(reqs[sp].output().path, weights_only=False)
            train_feats = payload["features"]

            with timed_event(
                "pair_model_train_retrieval",
                species=str(sp),
                n_train=int(len(sp_train)),
                train_pair_topk=int(train_pair_topk),
            ):
                idx, sims = topk_search_gpu(
                    train_feats,
                    train_feats,
                    k=min(train_pair_topk, max(1, len(sp_train) - 1)),
                    exclude_self=True,
                    same_collection=True,
                )
            nbrs = build_neighbor_sets(idx)

            # Mine balanced positive/negative pairs per image.
            max_pos = int(cfg.get("max_pos_per_img", 6))
            max_neg = int(cfg.get("max_neg_per_img", 6))
            selected: List[Tuple[int, int, float, int]] = []
            seen = set()
            for i, row in enumerate(idx):
                pos_ct = 0
                neg_ct = 0
                for rank, j in enumerate(row):
                    j = int(j)
                    if i == j:
                        continue
                    a, b = (i, j) if i < j else (j, i)
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    same = int(
                        sp_train.iloc[a]["identity"] == sp_train.iloc[b]["identity"]
                    )
                    if same and pos_ct < max_pos:
                        selected.append((a, b, float(sims[i, rank]), rank))
                        pos_ct += 1
                    elif (not same) and neg_ct < max_neg:
                        selected.append((a, b, float(sims[i, rank]), rank))
                        neg_ct += 1

            if not selected:
                continue

            # When canonical UV is configured, swap the path_map so all
            # local-matching branches read UV PNGs instead of raw images.
            path_map: Dict[str, str] = {}
            view_path_map: Dict[str, Dict[str, str]] = {}
            use_canonical_uv = has_canonical_uv_step(cfg)
            if use_canonical_uv:
                preprocess_key = f"{sp}__preprocess_train"
                if preprocess_key not in reqs:
                    raise RuntimeError(
                        f"Canonical UV is configured for {sp} but "
                        f"PreprocessSplitImages(train) was not declared in "
                        f"FitPairModel.requires()."
                    )
                manifest = pd.read_parquet(reqs[preprocess_key].output().path)
                build_canonical_view_path_map_from_manifest(
                    manifest,
                    out=view_path_map,
                    synthetic_out=path_map,
                )
                build_path_map_from_manifest(
                    manifest,
                    use_canonical_uv=True,
                    out=path_map,
                )
                # Drop mined pairs touching images with no valid canonical UV.
                train_paths = sp_train["path"].astype(str).tolist()
                valid_idx = frozenset(
                    i for i, p in enumerate(train_paths) if p in view_path_map
                )
                # A: also intersect the neighbour sets so common_nbrs /
                # mutual_topk features use only mappable neighbours.
                nbrs = [s & valid_idx for s in nbrs]
                before = len(selected)
                selected = [
                    s for s in selected if s[0] in valid_idx and s[1] in valid_idx
                ]
                # B: a canonical-configured species that ends up with zero
                # mineable pairs is a hard error — silently skipping would
                # leave the species without a calibrator while still
                # training the global model on other species' raw-image
                # data, which is a worse outcome than re-running.
                if not selected:
                    raise RuntimeError(
                        f"FitPairModel: canonical UV is configured for {sp} "
                        f"but every one of {before} mined train pair(s) was "
                        f"dropped because at least one endpoint has no "
                        f"valid canonical UV. Inspect the train manifest at "
                        f"{reqs[preprocess_key].output().path} — likely "
                        f"every train image failed canonical UV inference."
                    )
                if len(selected) != before:
                    print(
                        f"[pair-model] {sp}: dropped "
                        f"{before - len(selected)}/{before} mined pairs "
                        f"with missing canonical UV"
                    )
            store = LocalFeatureStore(
                root_dir=str(self.data_root),
                max_side=int(cfg.get("local_max_side", 512)),
                max_kp=int(cfg.get("local_max_kp", 2048)),
                active_branches=tuple(
                    cfg.get(
                        "active_local_branches",
                        ["lg_superpoint", "lg_sift", "lg_aliked", "lg_disk"],
                    )
                ),
                device=device,
                path_map=path_map,
                require_path_map=use_canonical_uv,
            )
            if use_canonical_uv:
                store = CanonicalViewSelectingStore(
                    store,
                    view_path_map,
                    policy=str(
                        cfg.get("canonical_match_view_policy", "best_histogram")
                    ),
                )
            with timed_event(
                "pair_model_local_matching",
                species=str(sp),
                n_pairs=int(len(selected)),
            ):
                pair_df = build_pair_df(
                    left_meta=sp_train,
                    right_meta=sp_train,
                    pairs=selected,
                    local_store=store,
                    neighbor_sets=nbrs,
                    symmetric=True,
                    with_label=True,
                )
            if len(pair_df):
                train_pair_dfs[sp] = pair_df
            del store

        if not train_pair_dfs:
            raise RuntimeError(
                "FitPairModel: no labeled train pairs were mined across species; "
                "cannot train pair model."
            )

        with timed_event(
            "pair_model_fit",
            species="global",
            species_count=int(len(train_pair_dfs)),
            total_pairs=int(sum(len(df) for df in train_pair_dfs.values())),
        ):
            model, global_iso, species_iso, feature_cols = (
                fit_pair_model_with_species_calibration(train_pair_dfs)
            )

        out = self.output()
        with atomic_write_path(out["model"].path) as tmp_path:
            with open(tmp_path, "wb") as f:
                pickle.dump(model, f)
        with atomic_write_path(out["iso_map"].path) as tmp_path:
            with open(tmp_path, "wb") as f:
                pickle.dump(
                    {
                        "global": global_iso,
                        "species": species_iso,
                        "feature_cols": feature_cols,
                    },
                    f,
                )


class ScorePairs(BaseTask):
    """Score matched test-test and test-train pairs via the fitted pair model.

    Loads ``RunLocalMatching`` output (per-species local-feature parquet) and
    the global ``FitPairModel`` output, applies the species-specific isotonic
    calibrator, and writes ``calibration/scored_pairs.parquet``.
    """

    def requires(self):
        return {
            "pairs": RunLocalMatching(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
            ),
            "model": FitPairModel(
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
            ),
        }

    def output(self):
        return self.output_path("calibration", "scored_pairs.parquet")

    def run(self):
        reqs = self.requires()

        pair_df = pd.read_parquet(reqs["pairs"].output().path)
        with open(reqs["model"].output()["model"].path, "rb") as f:
            model = pickle.load(f)
        with open(reqs["model"].output()["iso_map"].path, "rb") as f:
            iso_payload = pickle.load(f)

        feature_cols = iso_payload["feature_cols"]
        species_iso = iso_payload["species"]
        iso = species_iso.get(str(self.species), iso_payload["global"])

        if len(pair_df) == 0:
            pair_df["p_same"] = pd.Series(dtype=np.float32)
            scored = pair_df
        else:
            with timed_event(
                "score_pairs",
                species=str(self.species),
                n_pairs=int(len(pair_df)),
            ):
                scored = predict_pair_prob(model, iso, pair_df, feature_cols)

        with atomic_write_path(self.output().path) as tmp_path:
            scored.to_parquet(tmp_path, index=False)
