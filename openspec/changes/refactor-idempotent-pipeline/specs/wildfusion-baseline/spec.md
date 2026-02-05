## ADDED Requirements

### Requirement: Idempotent Data Preparation
The `lynx-prepare` command SHALL skip images whose output files (`{name}_rgb.png`, `{name}_mask.png`) already exist in the output directory. When `--force` is passed, all images SHALL be re-processed regardless of existing outputs. The command SHALL report the number of skipped and processed images.

#### Scenario: Re-run after partial completion
- **WHEN** `lynx-prepare` is run and 500 of 1000 images already exist in the output directory
- **THEN** only the remaining 500 images are processed
- **AND** the command logs "Skipped 500, processed 500"

#### Scenario: Force re-processing
- **WHEN** `lynx-prepare --force` is run and all images already exist
- **THEN** all images are re-processed

### Requirement: Unified Fauna Inference and UV Extraction
The system SHALL provide a `lynx-infer` command that runs Fauna 3D reconstruction and UV texture extraction in a single pass per image. The command SHALL load the Fauna model once and produce meshes, poses, renders, and UV textures for each input image. This replaces the separate `lynx-inference` and `lynx-extract-uv` commands which redundantly run Fauna inference twice.

#### Scenario: Single-pass inference produces all outputs
- **WHEN** `lynx-infer` is run on a prepared image directory
- **THEN** for each input image, the following outputs are produced: `{name}_mesh.obj`, `{name}_pose.txt`, `{name}_render.png`, `{name}_uv.png`, `{name}_vis.png`

### Requirement: Idempotent Inference
The `lynx-infer` command SHALL skip images whose complete set of output files already exist. An image SHALL be re-processed if any of its expected output files are missing. When `--force` is passed, all images SHALL be re-processed.

#### Scenario: Resume after crash
- **WHEN** `lynx-infer` is re-run after a crash that processed 30000 of 39760 images
- **THEN** only the remaining 9760 images are processed
- **AND** existing outputs for the first 30000 images are not overwritten

#### Scenario: Partial outputs trigger re-processing
- **WHEN** an image has `{name}_mesh.obj` but is missing `{name}_uv.png`
- **THEN** that image is re-processed and all its outputs are regenerated
