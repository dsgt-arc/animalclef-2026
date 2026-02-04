## MODIFIED Requirements

### Requirement: Dataset Selection

The system SHALL allow selecting a WildlifeDatasets dataset by name or alias for WildFusion baseline runs.

#### Scenario: CLI dataset override (Giraffes and Zebras)

- **WHEN** a user runs a CLI command with `--dataset gzgc`
- **THEN** the pipeline resolves the dataset to `datasets.GiraffeZebraID` and uses it for downloads and splits

### Requirement: Dataset-Scoped Outputs

The system SHALL store processed outputs under a dataset-specific subdirectory to prevent collisions across datasets.

#### Scenario: Multi-dataset runs

- **WHEN** WhaleSharkID and GZGC runs share a `--data-root`
- **THEN** outputs are stored under separate `processed/<dataset_slug>/` directories
