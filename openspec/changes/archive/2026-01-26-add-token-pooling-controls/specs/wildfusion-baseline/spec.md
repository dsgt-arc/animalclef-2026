## ADDED Requirements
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
