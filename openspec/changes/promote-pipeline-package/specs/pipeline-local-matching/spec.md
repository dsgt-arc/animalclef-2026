## ADDED Requirements

### Requirement: Local feature matching branches in `animalclef.matching`
The system SHALL expose `OfficialLightGlueBranch` and `KorniaSIFTBranch` as importable classes. Each branch SHALL implement a `match(path_a, path_b) -> float` interface returning a match score between two image paths.

#### Scenario: LightGlue branch returns scalar score
- **WHEN** `branch.match(path_a, path_b)` is called with two valid image paths
- **THEN** a float score in `[0, inf)` is returned representing inlier count or confidence

#### Scenario: Branch respects max_side config
- **WHEN** a branch is constructed with `max_side=1024`
- **THEN** images are resized so their longest side does not exceed 1024 pixels before keypoint extraction

### Requirement: Per-path image cache in LocalFeatureStore
The system SHALL provide a `LocalFeatureStore` class that caches decoded images and extracted local features by file path. A path SHALL be decoded at most once per store instance.

#### Scenario: Image decoded once per path
- **WHEN** `store.get_or_extract(path, branch)` is called twice with the same path
- **THEN** the image is decoded and features are extracted only on the first call

#### Scenario: Store cleared between species
- **WHEN** `store.clear()` is called
- **THEN** all cached images and features are released from memory

### Requirement: Active branch filtering
The system SHALL respect `config.active_local_branches` (a tuple of branch keys) and only run the branches listed, matching the original `ACTIVE_LOCAL_BRANCHES` constant.

#### Scenario: Inactive branch not executed
- **WHEN** `config.active_local_branches = ("lg_superpoint",)` and matching is run
- **THEN** `KorniaSIFTBranch` and other inactive branches produce no keypoints and their scores are not included in the pair features
