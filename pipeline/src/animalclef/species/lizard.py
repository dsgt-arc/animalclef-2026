"""TexasHornedLizards override: discovery-only, no known-identity attach.

Lizards have no train set, so ``attach_components_to_known`` is
unreachable. This module replaces only the clustering + submission leaves
of the DAG; every upstream stage (features / retrieval / matching / pair
model / score) runs unchanged.

::

    ExtractGlobalFeatures  ──► TopKRetrieval  ──► RunLocalMatching
                                                        │
                                                        ▼
                                                   ScorePairs
                                                        │
                                                        ▼
                                            LizardClusterSpecies
                                            (skip attach_components_to_known;
                                             write empty comp_attach.json)
                                                        │
                                                        ▼
                                            LizardBuildSubmission
                                            (points requires() at
                                             LizardClusterSpecies)

Note: ``requires()`` MUST forward every ``BaseTask`` parameter including
``limit``. Forgetting ``limit`` here once caused a 20-sample smoke run to
explode into a 30-minute full-dataset timeout.
"""

from __future__ import annotations

import pandas as pd

from ..data import get_species_meta, load_dataset
from ..timing import timed_event
from ..tasks.clustering import (
    ClusterSpecies,
    cluster_test_pairs,
    write_labels_and_attach,
)
from ..tasks.submission import BuildSpeciesSubmission


class LizardClusterSpecies(ClusterSpecies):
    """Clustering without the known-identity attachment step.

    Lizards have no train set, so the attach-to-known step is unreachable
    anyway; this subclass just short-circuits it and writes an empty
    ``comp_attach`` dict instead of touching ``pair_tg``.
    """

    def run(self):
        cfg = self.species_cfg()
        cfg.setdefault("cluster_method", "cc")
        cfg.setdefault(
            "active_local_branches",
            ["lg_superpoint", "lg_sift", "lg_aliked", "lg_disk"],
        )

        scored = pd.read_parquet(self.requires().output().path)
        pair_tt = scored[scored["collection"] == "tt"].reset_index(drop=True)

        dataset = load_dataset(str(self.data_root))
        sp_test = get_species_meta(
            dataset.metadata, str(self.species), "test", limit=int(self.limit)
        )

        with timed_event(
            "cluster_test_pairs",
            species=str(self.species),
            n_test=int(len(sp_test)),
            n_edges=int(len(pair_tt)),
            cluster_method=str(cfg.get("cluster_method", "cc")),
        ):
            comp_labels = cluster_test_pairs(pair_tt, len(sp_test), cfg)

        outs = self.output()
        write_labels_and_attach(
            outs["labels"].path, outs["attach"].path, comp_labels, {}
        )


class LizardBuildSubmission(BuildSpeciesSubmission):
    """Submission builder wired to the lizard-specific clustering task."""

    def requires(self):
        return LizardClusterSpecies(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
            limit=self.limit,
        )
