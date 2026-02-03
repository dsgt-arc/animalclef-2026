# wildfusion-baseline Specification

## Purpose
TBD - created by archiving change update-dinov2-input-size. Update Purpose after archive.
## Requirements
### Requirement: Dataset Selection

The system SHALL allow selecting a WildlifeDatasets dataset by name or alias for WildFusion baseline runs.

#### Scenario: CLI dataset override

- **WHEN** a user runs a CLI command with `--dataset gzgc`
- **THEN** the pipeline resolves the dataset to `datasets.GiraffeZebraID` and uses it for downloads and splits

#### Scenario: CLI dataset override (WhaleShark)
- **WHEN** a user runs a CLI command with `--dataset whaleshark`
- **THEN** the pipeline resolves the dataset to `datasets.WhaleSharkID` and uses it for downloads and splits

### Requirement: Dataset-Scoped Outputs

The system SHALL store processed outputs under a dataset-specific subdirectory to prevent collisions across datasets.

#### Scenario: Multi-dataset runs

- **WHEN** WhaleSharkID and GZGC runs share a `--data-root`
- **THEN** outputs are stored under separate `processed/<dataset_slug>/` directories

### Requirement: Dataset Metadata in Results

The system SHALL include the dataset identifier in timing metadata and result JSON artifacts.

#### Scenario: Result inspection

- **WHEN** a results JSON is opened
- **THEN** it includes a `dataset` field matching the CLI selection

### Requirement: DINOv2 model-specific preprocessing
The wildfusion-baseline pipelines SHALL use the model-specific evaluation transforms resolved by timm for DINOv2 extractors to match the model's required input resolution and normalization.

#### Scenario: DINOv2 transform from timm config
- **WHEN** a pipeline or feature extractor uses `dinov2-vits14`, `dinov2-vitb14`, or `dinov2-vitl14`
- **THEN** the pipeline MUST apply the transform produced by `timm.data.resolve_model_data_config` and `timm.data.create_transform`, resulting in the model's configured image size (518 x 518 for `vit_*_patch14_dinov2`).

#### Scenario: Other model preprocessing remains unchanged
- **WHEN** a non-DINOv2 extractor is selected
- **THEN** the pipeline MUST preserve the existing preprocessing defaults for that model family.

### Requirement: Token Pooling CLI Configuration
The system SHALL expose CLI options to select token source and token reduction for global extractors on the knn, fusion, and tune-mu commands.

#### Scenario: CLI token pooling override
- **WHEN** a user runs `wildfusion-baseline knn --extractor dinov3-vitb16 --token-source patch --token-reduce avg`
- **THEN** the pipeline pools patch tokens using average reduction for feature extraction.

### Requirement: Token Pooling Validation
The system SHALL reject token-source selections that are unsupported by the chosen extractor with a clear error message.

#### Scenario: Unsupported token source
- **WHEN** a user selects `--token-source reg` for an extractor without register tokens
- **THEN** the CLI exits with an error that identifies the unsupported token source.

### Requirement: Token Pooling Metadata and Output Isolation
The system SHALL record token pooling selections in timing/results metadata and incorporate them into artifact filenames to avoid collisions.

#### Scenario: Distinct outputs per token pool
- **WHEN** two runs differ only in token pooling configuration
- **THEN** their artifact filenames differ and their JSON metadata includes the selected token source and reduction.

### Requirement: DINOv2 Register Variants
The system SHALL accept DINOv2 reg4 extractor variants to enable register-token pooling experiments.

#### Scenario: DINOv2 reg4 extractor selection
- **WHEN** a user runs `wildfusion-baseline knn --extractor dinov2-vitb14-reg4`
- **THEN** the pipeline loads the DINOv2 reg4 weights for that variant.

### Requirement: CLI bbox toggle
The wildfusion-baseline CLI SHALL expose a boolean `--use-bbox` option to enable bbox cropping for supported datasets.

#### Scenario: CLI bbox enabled
- **WHEN** a user runs a CLI command with `--use-bbox`
- **THEN** the pipeline MUST use bbox cropping for WhaleSharkID and GiraffeZebraID datasets.

#### Scenario: CLI bbox disabled
- **WHEN** a user omits `--use-bbox`
- **THEN** the pipeline MUST use full images and MUST NOT require bbox annotations.

### Requirement: WildMe bbox preprocessing
The wildfusion-baseline pipeline SHALL apply bounding box cropping for WhaleSharkID and GiraffeZebraID when `--use-bbox` is enabled, using COCO annotations stored under each dataset root.

#### Scenario: WhaleSharkID bbox loading
- **WHEN** the dataset is WhaleSharkID and `--use-bbox` is enabled
- **THEN** the pipeline MUST load bounding boxes from `whaleshark.coco/annotations/instances_train2020.json`.

#### Scenario: GZGC bbox loading
- **WHEN** the dataset is GiraffeZebraID and `--use-bbox` is enabled
- **THEN** the pipeline MUST load bounding boxes from `gzgc.coco/annotations/instances_train2020.json`.

### Requirement: Bounding box coverage enforcement
The wildfusion-baseline pipeline SHALL require a bounding box for every selected image when `--use-bbox` is enabled for WhaleSharkID or GiraffeZebraID.

#### Scenario: Missing bbox entries
- **WHEN** any image in the selected split lacks a bounding box entry
- **THEN** the pipeline MUST fail with a clear error describing the missing coverage.

### Requirement: Default data root resolution
The wildfusion-baseline CLI and Luigi tasks SHALL default `data_root` to `~/scratch/animalclef` (symlinked at `data/`) and resolve dataset directories under `<data_root>/<dataset_slug>/`.

#### Scenario: Default root resolution
- **WHEN** a user omits `--data-root`
- **THEN** WhaleSharkID resolves under `~/scratch/animalclef/whalesharkid/` and GiraffeZebraID resolves under `~/scratch/animalclef/giraffezebraid/`.

### Requirement: Full-image preprocessing for other datasets
The wildfusion-baseline pipeline SHALL load full images for datasets other than WhaleSharkID or GiraffeZebraID, even when `--use-bbox` is set.

#### Scenario: Dataset without bbox annotations
- **WHEN** a dataset other than WhaleSharkID or GiraffeZebraID is selected
- **THEN** the pipeline MUST load full images and MUST NOT require bbox annotations.

