"""AnimalCLEF 2026 pipeline — shared baseline package.

Origin
------
Lifted from ``users/evan/clef-winner/animalclef-2026-pipeline.py`` per
OpenSpec change ``promote-pipeline-package`` (GitHub issue #5). See
``pipeline/README.md`` for the full architecture write-up and
``AGENTS.md`` for PACE-specific conventions.

Package map
-----------
::

    animalclef/
    ├── cli.py           Typer CLI (`animalclef species`, `animalclef merge`)
    ├── __main__.py      Console-script entry point
    ├── data.py          Dataset loading, split/metadata helpers, SquarePad
    ├── models.py        MiewID / MegaDescriptor wrappers + process-local cache
    ├── tasks/           Luigi task graph (one module per DAG stage)
    │   ├── base.py          BaseTask, ALL_SPECIES, SPECIES_WITH_TRAIN
    │   ├── features.py      ExtractGlobalFeatures (GPU)
    │   ├── retrieval.py     TopKRetrieval + pair enumeration (GPU)
    │   ├── matching.py      RunLocalMatching + LightGlue/SIFT branches (GPU)
    │   ├── calibration.py   FitPairModel + ScorePairs (LightGBM + isotonic)
    │   ├── clustering.py    ClusterSpecies (union-find / Leiden) + attach-to-known
    │   └── submission.py    BuildSpeciesSubmission + MergeSubmission
    └── species/         Per-species overrides (registered via species.base)

Per-species DAG
---------------
::

                ExtractGlobalFeatures(backbone, split)
                                │
                ┌───────────────┴───────────────┐
                ▼                               ▼
       TopKRetrieval(backbone)            FitPairModel  (global;
                │                          pulls train features for
                ▼                          every SPECIES_WITH_TRAIN)
       RunLocalMatching                        │
                │                               │
                └───────────────┬───────────────┘
                                ▼
                          ScorePairs
                                │
                                ▼
                         ClusterSpecies
                                │
                                ▼
                    BuildSpeciesSubmission
                                │
                                ▼ (per-species CSV)
                         MergeSubmission
                                │
                                ▼
                         submission.csv

Luigi's ``output-as-cache`` model means you can rerun a single stage by
deleting its artefact directory and letting the DAG replay it.
"""
