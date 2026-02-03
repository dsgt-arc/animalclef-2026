## ADDED Requirements

### Requirement: SAM3 mask precompute datasets
The system SHALL precompute SAM3 masks for WhaleSharkID and GiraffeZebraID using COCO bounding boxes and SHALL reject unsupported datasets.

#### Scenario: WhaleSharkID bbox loading
- **WHEN** a user runs the SAM3 mask precompute pipeline with `--dataset WhaleSharkID`
- **THEN** the pipeline loads bounding boxes from `whaleshark.coco/annotations/instances_train2020.json` under the dataset root.

#### Scenario: GiraffeZebraID bbox loading
- **WHEN** a user runs the SAM3 mask precompute pipeline with `--dataset GiraffeZebraID`
- **THEN** the pipeline loads bounding boxes from `gzgc.coco/annotations/instances_train2020.json` under the dataset root.

#### Scenario: Unsupported dataset
- **WHEN** a user supplies any other dataset name
- **THEN** the pipeline exits with a clear unsupported dataset error.

#### Scenario: Missing bbox coverage
- **WHEN** any selected image lacks a bounding box entry
- **THEN** the pipeline fails with a clear error that identifies missing coverage.

### Requirement: Text and box prompt selection
The system SHALL invoke SAM3 with both text prompts and bounding box prompts, supporting multi-prompt text lists. Dataset-specific prompt mapping SHALL be used when `mask_prompt` is `auto` and user-provided prompts otherwise.

#### Scenario: WhaleSharkID auto prompt
- **WHEN** `mask_prompt` is `auto` for WhaleSharkID
- **THEN** the SAM3 text prompt is `whale shark` and each bbox is passed as an `input_box`.

#### Scenario: GZGC multi-prompt auto
- **WHEN** `mask_prompt` is `auto` for GiraffeZebraID
- **THEN** the SAM3 text prompts are `giraffe` and `zebra` in the same call and each bbox is passed as an `input_box`.

#### Scenario: Explicit multi-prompt override
- **WHEN** `mask_prompt` is set to `giraffe,zebra`
- **THEN** the pipeline uses both prompts for all boxes in the same SAM3 call.

### Requirement: Per-image mask composition
The system SHALL write one binary mask per image path by combining SAM3 instance masks produced for all prompted boxes in that image.

#### Scenario: Multiple boxes per image
- **WHEN** an image contains multiple bounding boxes
- **THEN** the output mask is the union of the predicted instance masks for that image.

### Requirement: Mask artifacts and overlays
The system SHALL write mask PNGs, overlay previews, and score logs in dataset-scoped locations keyed by `mask_prompt`.

#### Scenario: Standard output locations
- **WHEN** a mask is generated for dataset `<dataset_slug>` with `mask_prompt=auto`
- **THEN** the mask is saved under `<data_root>/processed/<dataset_slug>/masks/sam3/auto/<relative_image_path>.png`
- **THEN** an overlay preview is saved under `<data_root>/scratch/sam3_overlays/<dataset_slug>/auto/<relative_image_path>.png`
- **THEN** a `scores.jsonl` file is written under `<data_root>/processed/<dataset_slug>/masks/sam3/auto/scores.jsonl`
