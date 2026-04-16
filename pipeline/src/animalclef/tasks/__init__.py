"""Luigi task graph for the AnimalCLEF 2026 pipeline.

Every module in this subpackage owns one DAG stage. All tasks inherit from
:class:`animalclef.tasks.base.BaseTask` (which carries the shared Luigi
params ``species``, ``data_root``, ``artifact_root``, ``config_path``,
``limit``), so you can read any single task module in isolation.

Stage order
-----------
::

    features.ExtractGlobalFeatures       (GPU)
            │
            ├─► retrieval.TopKRetrieval            (GPU)
            │           │
            │           ▼
            └─► matching.RunLocalMatching          (GPU)
                        │
                        ▼
            calibration.FitPairModel               (LightGBM + isotonic; global)
                        │
                        ▼
            calibration.ScorePairs                 (per-species)
                        │
                        ▼
            clustering.ClusterSpecies              (union-find or Leiden)
                        │
                        ▼
            submission.BuildSpeciesSubmission      (per-species CSV)
                        │
                        ▼
            submission.MergeSubmission             (concat all species)

Artefact layout under ``artifact_root``
---------------------------------------
::

    {artifact_root}/
        pair_model/
            pair_model.pkl                   (FitPairModel; global)
            iso_map.pkl
        {species}/
            features/{backbone}_{split}.pt   (ExtractGlobalFeatures)
            retrieval/knn_{backbone}.npz     (TopKRetrieval)
            matching/pairs.parquet           (RunLocalMatching)
            calibration/scored_pairs.parquet (ScorePairs)
            clustering/labels.npy            (ClusterSpecies)
            clustering/comp_attach.json      (ClusterSpecies)
            submission/species_submission.csv (BuildSpeciesSubmission)
        submission/submission.csv            (MergeSubmission)

GPU tasks declare ``resources = {"gpu": 1}``; the CLI registers a single GPU
resource so only one GPU task runs at a time even with ``--workers > 1``.
"""
