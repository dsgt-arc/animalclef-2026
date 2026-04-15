## ADDED Requirements

### Requirement: GPU top-k cosine retrieval in `animalclef.retrieval`
The system SHALL provide `topk_search_gpu(query_feats, db_feats, k, chunk_size) -> (indices, similarities)` that performs batched cosine similarity search on GPU and returns the top-k indices and similarity scores for each query.

#### Scenario: Returns correct shapes
- **WHEN** `topk_search_gpu(query_feats, db_feats, k=50)` is called with Q query and D database vectors
- **THEN** returned indices have shape `(Q, 50)` and similarities have shape `(Q, 50)`

#### Scenario: Chunked processing for large databases
- **WHEN** `chunk_size` is smaller than the database size
- **THEN** the function processes the database in chunks and returns the same result as full-batch search

### Requirement: Symmetric pair enumeration
The system SHALL provide `unique_sym_pairs(knn_idx, knn_sim) -> List[Tuple[int, int, float, int]]` that deduplicates (i, j) and (j, i) pairs and returns each unique pair once with the associated similarity and rank.

#### Scenario: No duplicate pairs
- **WHEN** `unique_sym_pairs(knn_idx, knn_sim)` is called
- **THEN** each unordered pair (i, j) appears at most once in the result

### Requirement: Neighbor set construction
The system SHALL provide `build_neighbor_sets(knn_idx) -> List[set]` returning one set per query containing all its k-nearest neighbor indices, used for common-neighbor-count features.

#### Scenario: Neighbor sets have correct cardinality
- **WHEN** `build_neighbor_sets(knn_idx)` is called with shape `(N, k)`
- **THEN** the returned list has length N and each set has at most k elements

### Requirement: Directed pair listing
The system SHALL provide `directed_pairs(knn_idx, knn_sim) -> List[Tuple[int, int, float, int]]` that returns all (query, neighbor, sim, rank) tuples without deduplication, for use in asymmetric scoring features.

#### Scenario: Directed pairs count matches k×N
- **WHEN** `directed_pairs(knn_idx, knn_sim)` is called with shape `(N, k)`
- **THEN** the returned list has exactly N×k entries
