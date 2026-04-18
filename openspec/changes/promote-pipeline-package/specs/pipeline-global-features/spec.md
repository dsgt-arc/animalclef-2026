## ADDED Requirements

### Requirement: Global feature extraction in `animalclef.features`
The system SHALL provide an `extract_global_features(model, loader, config: PipelineConfig) -> torch.Tensor` function that runs inference and returns a float16 tensor of shape `(N, D)` where N is the number of images and D is the embedding dimension.

#### Scenario: Features extracted under inference mode
- **WHEN** `extract_global_features(model, loader, config)` is called
- **THEN** no gradients are computed (verified by `torch.no_grad()` context) and AMP is applied when `config.global_amp_enabled` is True

#### Scenario: Per-backbone normalization applied
- **WHEN** features are extracted for a MegaDescriptor model
- **THEN** each feature vector is L2-normalized before being stored, matching the original per-backbone normalization behavior

### Requirement: Explicit on-disk feature cache
The system SHALL provide `save_features(path, features, image_ids)` and `load_features(path) -> (tensor, image_ids)` functions. The cache SHALL be stored as a `.pt` file containing both the tensor and the associated image ID list.

#### Scenario: Cache round-trip preserves values
- **WHEN** `save_features(path, tensor, ids)` followed by `load_features(path)` is called
- **THEN** the returned tensor is equal to the original (within float16 precision) and image IDs are identical

#### Scenario: Cache path derived from config
- **WHEN** `feature_cache_path(config, model_type, dataset, split)` is called
- **THEN** it returns `{config.cache_dir}/{model_type}_{dataset}_{split}.pt`

### Requirement: Cache-aware extraction entry point
The system SHALL provide a `get_or_extract_features(model_type, dataset_df, config)` function that loads from cache if it exists and is fresh, otherwise runs extraction and saves the result.

#### Scenario: Cache hit skips extraction
- **WHEN** the cache file exists and `get_or_extract_features` is called
- **THEN** no forward passes are run (model is not invoked)

#### Scenario: Cache miss triggers extraction and save
- **WHEN** no cache file exists and `get_or_extract_features` is called
- **THEN** features are extracted, saved to the cache path, and returned
