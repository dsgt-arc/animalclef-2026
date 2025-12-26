## ADDED Requirements

### Requirement: Open-Set Cross-Validation

The system SHALL provide k-fold cross-validation at the individual level using wildlife-datasets OpenSetSplit.

#### Scenario: Generate CV folds

- **WHEN** given a dataset DataFrame with identity and species columns
- **THEN** generate k folds with known/unknown individual splits

### Requirement: Competition Metrics

The system SHALL compute BAKS, BAUS, and geometric mean score using wildlife_datasets.metrics functions.

#### Scenario: Evaluate fold

- **WHEN** given predictions and ground truth
- **THEN** compute BAKS via metrics.BAKS, BAUS via metrics.BAUS

#### Scenario: Compute final score

- **WHEN** given BAKS and BAUS values
- **THEN** return geometric mean sqrt(BAKS * BAUS)

### Requirement: MegaDescriptor Baseline

The system SHALL provide a working baseline using MegaDescriptor embeddings.

#### Scenario: Extract features

- **WHEN** given image paths
- **THEN** return embeddings using wildlife_tools.features.DeepFeatures

#### Scenario: Predict identities

- **WHEN** given query and database embeddings
- **THEN** return predictions using KNN with unknown threshold

### Requirement: Leaderboard Correlation Diagnostics

The system SHALL track metrics that predict leaderboard correlation.

#### Scenario: Track public/private correlation

- **WHEN** completing cross-validation
- **THEN** report correlation between public and private split scores

#### Scenario: Track species-level metrics

- **WHEN** completing cross-validation
- **THEN** report per-species BAKS, BAUS, and score breakdowns
