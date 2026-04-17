## ADDED Requirements

### Requirement: Principled dev benchmark root
The system SHALL generate a reproducible dev benchmark root from the full AnimalCLEF competition data that preserves individual-level structure for the labeled species and provides held-out labels for ARI evaluation.

#### Scenario: Build derived dev root
- **WHEN** the operator runs the dev-root builder on the full competition data root
- **THEN** the system creates a derived root with `metadata.csv`, `sample_submission.csv`, `dev_truth.csv`, and `dev_manifest.json`
- **AND** the derived root reuses the source image tree without duplicating image files
- **AND** test identities in the pipeline-facing metadata are blanked

#### Scenario: Labeled species split by identity
- **WHEN** the dev-root builder processes Lynx, Salamander, and Sea Turtle training metadata
- **THEN** it selects identities deterministically with stratification over images-per-identity buckets
- **AND** it creates both known and unknown dev identities
- **AND** known dev identities retain at least one train image and one held-out test image

#### Scenario: Discovery-only Texas fallback
- **WHEN** the dev-root builder processes TexasHornedLizards
- **THEN** it falls back to deterministic image-level sampling because no labels are available

### Requirement: Optional heavy-operation timing profile
The system SHALL support optional timing measurements for heavy pipeline operations so benchmark jobs can compare dev-vs-full timing shares.

#### Scenario: Timing enabled by environment variable
- **WHEN** `ANIMALCLEF_TIMING_PATH` is set during a pipeline run
- **THEN** heavy operations append JSONL timing rows to that path
- **AND** the timing rows can be summarized into aggregate event durations

### Requirement: SLURM benchmark jobs
The system SHALL provide benchmark jobs that run via `sbatch` and wait for completion.

#### Scenario: Dev benchmark job
- **WHEN** the dev benchmark sbatch job runs
- **THEN** it creates or refreshes the dev root
- **AND** it runs the Luigi merge DAG on the derived root
- **AND** it reports wall time and ARI metrics

#### Scenario: Full-profile job
- **WHEN** the full-profile sbatch job runs
- **THEN** it runs the Luigi merge DAG on the full 100% competition data
- **AND** it writes a timing summary for heavy operations
