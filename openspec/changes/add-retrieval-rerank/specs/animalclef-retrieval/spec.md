## ADDED Requirements
### Requirement: Retrieval Rerank Configuration
The AnimalCLEF retrieval pipeline SHALL expose a `retrieval.rerank` configuration block that controls whether graph construction uses raw calibrated similarity or k-reciprocal/Jaccard reranking.

#### Scenario: Raw graph control
- **WHEN** `retrieval.rerank.method` is `none`
- **THEN** shortlist graph construction uses the calibrated global similarity matrix without reranking
- **AND** diagnostics record that reranking was disabled.

#### Scenario: K-reciprocal rerank enabled
- **WHEN** `retrieval.rerank.method` is `k_reciprocal_jaccard`
- **THEN** shortlist graph construction reranks the calibrated global similarity matrix before KNN selection
- **AND** diagnostics record the configured rerank parameters and whether reranking was applied.

### Requirement: Shared Retrieval Graph Path
The system SHALL apply the same rerank-aware shortlist behavior in calibration, validation, prediction, and pair benchmark flows.

#### Scenario: Consistent rerank path
- **WHEN** a run enables retrieval reranking
- **THEN** calibration, validation, prediction, and pair benchmark use the same rerank-aware shortlist logic
- **AND** no experiment-specific branch is required to enable reranking for experiment `004`.
