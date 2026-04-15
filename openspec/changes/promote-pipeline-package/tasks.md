## 1. Package Scaffold

- [ ] 1.1 Create `pipeline/` directory with `src/animalclef/` layout and empty `__init__.py` files for all modules
- [ ] 1.2 Write `pipeline/pyproject.toml` with all runtime deps (including `luigi`, `typer`, `torch<2.7`, `lightgbm`, `leidenalg`, `lightglue`, `kornia`, `wildlife-datasets`), `[project.scripts] animalclef = "animalclef.__main__:main"`, and PACE venv notes
- [ ] 1.3 Create `pipeline/species_config.yaml` with global defaults and per-species override stubs for all four species
- [ ] 1.4 Create stub module files: `data.py`, `models.py`, `cli.py`, `__main__.py`, `tasks/base.py`, `tasks/features.py`, `tasks/matching.py`, `tasks/retrieval.py`, `tasks/calibration.py`, `tasks/clustering.py`, `tasks/submission.py`, `species/base.py`, `species/sea_turtle.py`, `species/lizard.py`

## 2. Shared Helper Modules (no Luigi deps)

- [ ] 2.1 Port `SquarePad` transform class into `data.py`
- [ ] 2.2 Implement `load_dataset(data_root)`, `make_loader(dataset, **kwargs)`, `split_by_species(metadata)`, `get_train_test_split(metadata, species)` in `data.py`
- [ ] 2.3 Port `MiewIDWrapper`, `MegaDescriptorWrapper`, `patch_transformers_remote_model_compat()` into `models.py`
- [ ] 2.4 Implement `get_model(model_type, device)` with in-process instance cache and `get_global_transform(model_type, image_size)` in `models.py`
- [ ] 2.5 Write unit tests: SquarePad output shape, split_by_species coverage, get_model eval mode + cache hit, unknown model type raises

## 3. Luigi Base Task

- [ ] 3.1 Port `BaseTask` from experiment-004 pattern: `species`, `data_root`, `artifact_root` Luigi parameters; `output_path()` helper; `has_train` property
- [ ] 3.2 Define `ALL_SPECIES`, `SPECIES_WITH_TRAIN`, `BACKBONE_NAMES` constants in `tasks/base.py`

## 4. Feature Extraction Task

- [ ] 4.1 Port `extract_global_features()` (AMP, channels-last, per-backbone normalization) as a standalone function in `tasks/features.py`
- [ ] 4.2 Implement `ExtractGlobalFeatures(BaseTask)` Luigi task: `backbone` parameter, `output()` → `features/{backbone}_{split}.pt`, `resources = {"gpu": 1}`
- [ ] 4.3 Port image loading helpers: `pil_to_tensor_rgb`, `load_rgb_tensor`, `squeeze_batch_dict`, `to_device_dict`, `detach_cpu_dict`, `make_empty_local_feats`

## 5. Local Matching Task

- [ ] 5.1 Port `OfficialLightGlueBranch` (SuperPoint, DISK, ALIKED) into `tasks/matching.py`
- [ ] 5.2 Port `KorniaSIFTBranch` into `tasks/matching.py`
- [ ] 5.3 Port `LocalFeatureStore` with per-path image/feature cache
- [ ] 5.4 Implement `RunLocalMatching(BaseTask)` Luigi task: requires `TopKRetrieval`; active branches from config; `output()` → `matching/local_scores.parquet`; `resources = {"gpu": 1}`

## 6. Retrieval Task

- [ ] 6.1 Port `topk_search_gpu(query_feats, db_feats, k, chunk_size)` into `tasks/retrieval.py`
- [ ] 6.2 Port `build_neighbor_sets`, `unique_sym_pairs`, `directed_pairs` into `tasks/retrieval.py`
- [ ] 6.3 Implement `TopKRetrieval(BaseTask)` Luigi task: requires `ExtractGlobalFeatures` for each backbone; `output()` → `retrieval/knn_{backbone}.npz`; `resources = {"gpu": 1}`
- [ ] 6.4 Write unit tests: topk output shapes, symmetric pair deduplication, directed pair count

## 7. Calibration Task

- [ ] 7.1 Port `get_feature_cols`, `ensure_feature_cols`, `safe_train_calib_split` into `tasks/calibration.py`
- [ ] 7.2 Port `build_pair_df`, `orientation_features`, `common_neighbor_count` into `tasks/calibration.py`
- [ ] 7.3 Port `fit_pair_model_with_species_calibration` and `predict_pair_prob` into `tasks/calibration.py`
- [ ] 7.4 Implement `FitPairModel(BaseTask)` Luigi task: requires `TopKRetrieval` + `RunLocalMatching`; `output()` → `calibration/pair_model.pkl` + `calibration/iso_map.pkl`
- [ ] 7.5 Implement `ScorePairs(BaseTask)` Luigi task: requires `FitPairModel`; `output()` → `calibration/scored_pairs.parquet`
- [ ] 7.6 Write unit tests: feature col detection, train/calib split no-leak, predict_pair_prob range, build_pair_df shape

## 8. Clustering Task

- [ ] 8.1 Port `UnionFind`, `_edge_keep_mask`, `cluster_test_pairs_cc`, `cluster_test_pairs_leiden` into `tasks/clustering.py`
- [ ] 8.2 Implement `cluster_test_pairs` dispatcher (leiden vs cc from species config)
- [ ] 8.3 Port `attach_components_to_known` into `tasks/clustering.py`
- [ ] 8.4 Implement `ClusterSpecies(BaseTask)` Luigi task: requires `ScorePairs`; `output()` → `clustering/labels.npy`
- [ ] 8.5 Write unit tests: UnionFind, CC single-edge, Leiden dispatch, attach_components known-identity preservation

## 9. Submission Tasks

- [ ] 9.1 Port `make_submission_labels`, `compute_ari` into `tasks/submission.py`
- [ ] 9.2 Implement `BuildSpeciesSubmission(BaseTask)` Luigi task: requires `ClusterSpecies`; `output()` → `submission/{species}_submission.csv`
- [ ] 9.3 Implement `MergeSubmission` Luigi task: requires `BuildSpeciesSubmission` for all species; `output()` → `submission.csv`
- [ ] 9.4 Write unit tests: known identity format, cluster label format, ARI perfect/random cases

## 10. Per-Species Overrides

- [ ] 10.1 Implement `get_species_task(species, **params)` factory in `species/base.py` that returns the terminal Luigi task for a given species (defaulting to `BuildSpeciesSubmission`)
- [ ] 10.2 Implement `sea_turtle.py`: subclass `ExtractGlobalFeatures` to prepend FBCNN dejpeg → DRCT SR preprocessing stage in `requires()`
- [ ] 10.3 Implement `lizard.py`: subclass `ClusterSpecies` to skip `attach_components_to_known` (discovery-only, no known identities)

## 11. CLI and Entrypoint

- [ ] 11.1 Implement `_load_species_config(config_path, species_name)` merge helper in `cli.py`
- [ ] 11.2 Implement `_build(tasks, workers)` with `resources gpu=1` and `local_scheduler=True` in `cli.py`
- [ ] 11.3 Implement `animalclef species` Typer subcommand: resolves config → builds terminal task → calls `_build()`
- [ ] 11.4 Implement `animalclef merge` Typer subcommand: builds `MergeSubmission` across all species → calls `_build()`
- [ ] 11.5 Set `multiprocessing.set_start_method("spawn", force=True)` at CLI entry before any CUDA initialization
- [ ] 11.6 Wire `__main__.py` to call `app()` so both `python -m animalclef` and `animalclef` work

## 12. Integration Validation

- [ ] 12.1 Run both original script and `animalclef species SeaTurtleID2022` on a 100-image subset; assert submission CSVs are identical
- [ ] 12.2 Update PACE sbatch template to use `UV_PROJECT_ENVIRONMENT` pointing at pipeline venv
- [ ] 12.3 Verify `--workers 4` runs calibration + clustering for multiple species in parallel while GPU tasks serialize
