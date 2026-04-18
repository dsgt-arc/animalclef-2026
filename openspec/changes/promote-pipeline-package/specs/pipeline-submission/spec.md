## ADDED Requirements

### Requirement: Submission label generation in `animalclef.submission`
The system SHALL provide `make_submission_labels(test_df, cluster_labels, dataset_name) -> pd.Series` that maps cluster integer IDs to competition-format string labels of the form `cluster_{dataset}_{id}`, and known-identity rows retain their identity string.

#### Scenario: Known identities preserved
- **WHEN** `make_submission_labels` is called and a test image's cluster was attached to a known training identity
- **THEN** the output label for that image equals the training identity string

#### Scenario: New cluster labels formatted correctly
- **WHEN** a test image belongs to a new cluster (not a known identity)
- **THEN** its label has the form `cluster_SeaTurtleID2022_42` (dataset-prefixed)

### Requirement: Submission CSV writer
The system SHALL provide `write_submission(output_path, image_ids, labels)` that writes a CSV with columns `image_id` and `cluster`, matching the competition submission format.

#### Scenario: Output CSV has correct columns
- **WHEN** `write_submission(path, image_ids, labels)` is called
- **THEN** the CSV has exactly two columns: `image_id` and `cluster`, with one row per image

#### Scenario: No duplicate image_ids in output
- **WHEN** the submission CSV is written
- **THEN** each `image_id` appears exactly once

### Requirement: ARI evaluation helper
The system SHALL provide `compute_ari(labels_true, labels_pred) -> float` that returns the Adjusted Rand Index for a set of predictions, handling both string and integer label types.

#### Scenario: Perfect clustering returns ARI = 1.0
- **WHEN** `compute_ari(labels, labels)` is called with identical true and predicted labels
- **THEN** the return value is `1.0`

#### Scenario: Random clustering returns ARI near 0
- **WHEN** `compute_ari(true_labels, random_labels)` is called with uniformly random predicted labels
- **THEN** the return value is near `0.0` (within 0.1)
