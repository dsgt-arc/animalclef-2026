## ADDED Requirements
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
