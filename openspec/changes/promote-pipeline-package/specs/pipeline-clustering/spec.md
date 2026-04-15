## ADDED Requirements

### Requirement: Leiden clustering in `animalclef.clustering`
The system SHALL provide `cluster_test_pairs_leiden(pair_df, n_test, config) -> np.ndarray` that builds a weighted igraph from scored pairs and runs the Leiden algorithm to partition test images into clusters, returning a label array of length `n_test`.

#### Scenario: Output length matches n_test
- **WHEN** `cluster_test_pairs_leiden(pair_df, n_test=100, config)` is called
- **THEN** the returned array has exactly 100 elements

#### Scenario: Respects edge probability threshold from config
- **WHEN** `config.min_edge_prob` is set to 0.5
- **THEN** only pairs with `prob >= 0.5` are included as edges in the igraph

### Requirement: Connected-components clustering fallback
The system SHALL provide `cluster_test_pairs_cc(pair_df, n_test, config) -> np.ndarray` as an alternative to Leiden that uses `UnionFind` connected components.

#### Scenario: CC and Leiden agree on single-edge graph
- **WHEN** a pair_df with one high-confidence pair is clustered by both methods
- **THEN** both methods place that pair's images in the same cluster

### Requirement: Clustering dispatcher
The system SHALL provide `cluster_test_pairs(pair_df, n_test, config) -> np.ndarray` that delegates to Leiden or CC based on `config.clustering_method`.

#### Scenario: Dispatches to Leiden when configured
- **WHEN** `config.clustering_method = "leiden"` and `cluster_test_pairs` is called
- **THEN** `cluster_test_pairs_leiden` is invoked

### Requirement: Known-identity attachment
The system SHALL provide `attach_components_to_known(test_labels, train_df, test_df, pair_df, config) -> np.ndarray` that merges test clusters with known training identities when pair evidence supports it, exactly matching the original script's logic.

#### Scenario: Test cluster attached to known identity when prob exceeds threshold
- **WHEN** a test image has a high-confidence match to a known training identity
- **THEN** its cluster label is replaced with the training identity label

#### Scenario: Unmatched test clusters retain their own labels
- **WHEN** a test image has no high-confidence match to any known identity
- **THEN** its cluster label is a new unique identifier not present in training labels
