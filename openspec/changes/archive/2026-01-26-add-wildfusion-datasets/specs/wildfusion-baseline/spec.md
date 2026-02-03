## MODIFIED Requirements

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
