"""Leiden / connected-components clustering of scored pair graphs.

Stage 5 of the DAG. Turns the calibrated ``p_same`` pair graph into
discovery components, then attaches each component (where possible) to a
known training identity.

::

    ScorePairs ──► scored_pairs.parquet (columns: i, j, collection, p_same, ...)
                                │
                                │    split by ``collection`` column
                                │
                  ┌─────────────┴─────────────┐
                  ▼                           ▼
              pair_tt (test↔test)        pair_tg (test↔train)
                  │                           │
                  ▼                           ▼
          _edge_keep_mask           attach_components_to_known
          (tau_core OR supported    (pmax/margin/support thresholds;
           tau_expand edge)          only for SPECIES_WITH_TRAIN)
                  │                           │
                  ▼                           ▼
            cluster_test_pairs         {component_id -> train_identity}
            (cc | leiden)                     │
                  │                           │
                  ▼                           ▼
            labels.npy                 comp_attach.json
                                (both consumed by BuildSpeciesSubmission)

Dispatcher
----------
:func:`cluster_test_pairs` routes on ``cfg["cluster_method"]``:

- ``cc`` → :func:`cluster_test_pairs_cc` (scipy connected components on kept edges).
- ``leiden`` → :func:`cluster_test_pairs_leiden` (CPM partition).

Adding a clustering method
--------------------------
Add a ``cluster_test_pairs_<name>`` function and extend the dispatcher.

Discovery-only species
----------------------
Species without a train split (``TexasHornedLizards``) overrides this task
in ``species/lizard.py`` to short-circuit ``attach_components_to_known``
and emit an empty ``comp_attach``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable

import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..data import get_species_meta, load_dataset
from ..timing import timed_event
from .base import BaseTask, atomic_write_path
from .calibration import ScorePairs


SEED = 42


def write_labels_and_attach(
    labels_path: str,
    attach_path: str,
    comp_labels: np.ndarray,
    comp_attach: Dict[int, str],
) -> None:
    """Atomically write labels.npy + comp_attach.json.

    ``np.save`` appends ``.npy`` to a string path, so write through an
    explicit file handle to preserve the tmp filename used by
    ``atomic_write_path``.
    """
    with atomic_write_path(labels_path) as tmp_path:
        with open(tmp_path, "wb") as f:
            np.save(f, comp_labels)
    with atomic_write_path(attach_path) as tmp_path:
        with open(tmp_path, "w") as f:
            json.dump({int(k): str(v) for k, v in comp_attach.items()}, f)


def _edge_keep_mask(pair_df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Return a boolean mask selecting edges to keep for clustering.

    An edge is kept if it's a tau_core edge (``p_same >= tau_core``) OR a
    supported tau_expand edge (``p_same >= tau_expand`` AND mutual top-K AND
    enough common neighbours AND enough local-feature support).
    """
    if len(pair_df) == 0:
        return np.zeros((0,), dtype=bool)

    active_branches: Iterable[str] = cfg.get("active_local_branches", ())
    lg_support_cols = [
        f"{b}_s08"
        for b in active_branches
        if b.startswith("lg_") and f"{b}_s08" in pair_df.columns
    ]
    k_support_cols = [
        f"{b}_n"
        for b in active_branches
        if b.startswith("k_") and f"{b}_n" in pair_df.columns
    ]

    lg_support = (
        pair_df[lg_support_cols].max(axis=1).to_numpy(np.float32)
        if lg_support_cols
        else np.zeros(len(pair_df), dtype=np.float32)
    )
    k_support = (
        pair_df[k_support_cols].max(axis=1).to_numpy(np.float32)
        if k_support_cols
        else np.zeros(len(pair_df), dtype=np.float32)
    )

    core = pair_df["p_same"].to_numpy(np.float32) >= float(cfg["tau_core"])
    expand = (
        (pair_df["p_same"].to_numpy(np.float32) >= float(cfg["tau_expand"]))
        & (pair_df["mutual_topk"].to_numpy(np.int32) == 1)
        & (pair_df["common_nbrs"].to_numpy(np.int32) >= int(cfg["min_common_nbrs"]))
        & (
            (lg_support >= int(cfg["min_lg_strong_matches"]))
            | (k_support >= int(cfg["min_k_matches"]))
        )
    )
    return core | expand


def cluster_test_pairs_cc(
    pair_df: pd.DataFrame, n_test: int, cfg: Dict[str, Any]
) -> np.ndarray:
    """Connected-component clustering via scipy on kept edges."""
    if len(pair_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    keep = _edge_keep_mask(pair_df, cfg)
    kept_df = pair_df.loc[keep]

    if len(kept_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    rows = kept_df["i"].to_numpy(np.int32)
    cols = kept_df["j"].to_numpy(np.int32)
    data = np.ones(len(kept_df), dtype=np.int8)
    graph = csr_matrix((data, (rows, cols)), shape=(n_test, n_test))
    _, labels = connected_components(graph, directed=False)
    return pd.factorize(labels)[0].astype(np.int32)


def cluster_test_pairs_leiden(
    pair_df: pd.DataFrame, n_test: int, cfg: Dict[str, Any]
) -> np.ndarray:
    """Leiden / CPM community detection over the weighted kept-edge graph."""
    if len(pair_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    keep = _edge_keep_mask(pair_df, cfg)
    kept_df = pair_df.loc[
        keep, ["i", "j", "p_same", "mutual_topk", "common_nbrs"]
    ].copy()
    if len(kept_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    # Edge weight formula for Leiden community detection:
    #  1. Base weight = (p_same - floor), clipped to remove weak edges.
    #  2. +5% boost per mutual top-k rank (reciprocal neighbours are more reliable).
    #  3. +2% boost per common neighbour (up to 5; triangles signal community structure).
    floor = float(cfg.get("leiden_edge_floor", cfg["tau_expand"]))
    weights = np.clip(kept_df["p_same"].to_numpy(np.float64) - floor, 1e-6, None)
    weights *= 1.0 + 0.05 * kept_df["mutual_topk"].to_numpy(np.float64)
    weights *= 1.0 + 0.02 * np.clip(kept_df["common_nbrs"].to_numpy(np.float64), 0, 5)

    edges = [tuple(x) for x in kept_df[["i", "j"]].to_numpy(np.int32).tolist()]
    graph = ig.Graph(n=n_test, edges=edges, directed=False)
    graph.es["weight"] = weights.tolist()

    partition = la.find_partition(
        graph,
        la.CPMVertexPartition,
        weights="weight",
        resolution_parameter=float(cfg.get("leiden_resolution", 0.03)),
        n_iterations=int(cfg.get("leiden_n_iterations", -1)),
        max_comm_size=int(cfg.get("leiden_max_comm_size", 0)),
        seed=int(cfg.get("leiden_seed", SEED)),
    )
    labels = np.asarray(partition.membership, dtype=np.int32)
    return pd.factorize(labels)[0].astype(np.int32)


def cluster_test_pairs(
    pair_df: pd.DataFrame, n_test: int, cfg: Dict[str, Any]
) -> np.ndarray:
    """Dispatch to ``cluster_test_pairs_leiden`` or ``cluster_test_pairs_cc``."""
    method = cfg.get("cluster_method", "leiden")
    if method == "cc":
        return cluster_test_pairs_cc(pair_df, n_test, cfg)
    if method == "leiden":
        return cluster_test_pairs_leiden(pair_df, n_test, cfg)
    raise ValueError(f"Unknown cluster_method={method}")


def attach_components_to_known(
    comp_labels: np.ndarray,
    pair_tg: pd.DataFrame,
    train_meta: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Dict[int, str]:
    """Attach test components to best-supported known training identities.

    Returns a mapping ``component_id -> train_identity`` for every component
    that meets the (p, margin, support) thresholds.
    """
    if len(pair_tg) == 0 or len(train_meta) == 0:
        return {}

    out = pair_tg.copy()
    out["component"] = comp_labels[out["i"].values]
    out["train_identity"] = train_meta.iloc[out["j"].values]["identity"].values

    # Score each (component, train_identity) candidate by max/mean similarity
    # and support count (number of matching pairs).
    attachment_scores = (
        out.groupby(["component", "train_identity"])["p_same"]
        .agg(pmax="max", pmean="mean", support="count")
        .reset_index()
    )

    # For each component, attach to the best-scoring training identity
    # if it passes p/margin/support thresholds.
    comp_attach: Dict[int, str] = {}
    for comp, g in attachment_scores.groupby("component"):
        g = g.sort_values(["pmax", "pmean"], ascending=False).reset_index(drop=True)
        best = g.iloc[0]
        second = g.iloc[1]["pmax"] if len(g) > 1 else 0.0
        ok = (
            best["pmax"] >= cfg["known_attach_p"]
            and (best["pmax"] - second) >= cfg["known_attach_margin"]
            and int(best["support"]) >= cfg["known_attach_support"]
        )
        if ok:
            comp_attach[int(comp)] = str(best["train_identity"])
    return comp_attach


# ---------------------------------------------------------------------------
# Luigi task (Phase B stub).
# ---------------------------------------------------------------------------


class ClusterSpecies(BaseTask):
    """Cluster a species' test set from scored pairs and attach known IDs.

    Phase B: will load ``ScorePairs`` output, call ``cluster_test_pairs`` +
    ``attach_components_to_known``, and write ``clustering/labels.npy``
    plus ``clustering/comp_attach.json``.
    """

    def requires(self):
        return ScorePairs(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
            limit=self.limit,
        )

    def output(self):
        return {
            "labels": self.output_path("clustering", "labels.npy"),
            "attach": self.output_path("clustering", "comp_attach.json"),
        }

    def run(self):
        cfg = self.species_cfg()
        cfg.setdefault("cluster_method", "leiden")
        cfg.setdefault(
            "active_local_branches",
            ["lg_superpoint", "lg_sift", "lg_aliked", "lg_disk"],
        )

        scored = pd.read_parquet(self.requires().output().path)
        pair_tt = scored[scored["collection"] == "tt"].reset_index(drop=True)
        pair_tg = scored[scored["collection"] == "tg"].reset_index(drop=True)

        dataset = load_dataset(str(self.data_root))
        meta = dataset.metadata
        sp_test = get_species_meta(
            meta, str(self.species), "test", limit=int(self.limit)
        )
        sp_train = (
            get_species_meta(meta, str(self.species), "train", limit=int(self.limit))
            if self.has_train
            else pd.DataFrame()
        )

        with timed_event(
            "cluster_test_pairs",
            species=str(self.species),
            n_test=int(len(sp_test)),
            n_edges=int(len(pair_tt)),
            cluster_method=str(cfg.get("cluster_method", "leiden")),
        ):
            comp_labels = cluster_test_pairs(pair_tt, len(sp_test), cfg)

        comp_attach: Dict[int, str] = {}
        if len(sp_train) and len(pair_tg):
            with timed_event(
                "attach_components_to_known",
                species=str(self.species),
                n_train=int(len(sp_train)),
                n_edges=int(len(pair_tg)),
            ):
                comp_attach = attach_components_to_known(
                    comp_labels, pair_tg, sp_train, cfg
                )

        outs = self.output()
        write_labels_and_attach(
            outs["labels"].path, outs["attach"].path, comp_labels, comp_attach
        )
