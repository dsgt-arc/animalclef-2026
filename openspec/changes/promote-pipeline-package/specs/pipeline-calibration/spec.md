## ADDED Requirements

### Requirement: LightGBM pair model training in `animalclef.calibration`
The system SHALL provide `fit_pair_model_with_species_calibration(pair_df, config) -> (model, iso_map)` that trains a LightGBM binary classifier on pair features and fits a per-species `IsotonicRegression` calibrator, returning both.

#### Scenario: Model trained on labeled pairs
- **WHEN** `fit_pair_model_with_species_calibration(pair_df, config)` is called with a DataFrame containing `is_same` labels
- **THEN** a fitted LightGBM `Booster` is returned with non-zero feature importance

#### Scenario: Per-species isotonic calibration fitted
- **WHEN** the function returns `(model, iso_map)`
- **THEN** `iso_map` is a dict keyed by species name with a fitted `IsotonicRegression` per species

### Requirement: Pair probability prediction
The system SHALL provide `predict_pair_prob(model, iso_map, df, feature_cols) -> pd.DataFrame` that appends a `prob` column containing calibrated same-identity probabilities to the pair DataFrame.

#### Scenario: Probabilities in [0, 1]
- **WHEN** `predict_pair_prob(model, iso_map, df, feature_cols)` is called
- **THEN** all values in the returned `prob` column are in `[0.0, 1.0]`

### Requirement: Train/calibration split respecting species groups
The system SHALL provide `safe_train_calib_split(pair_df) -> (train_df, calib_df)` that splits pairs into training and calibration sets while keeping all pairs from the same identity group in the same split.

#### Scenario: No identity leaks across splits
- **WHEN** `safe_train_calib_split(pair_df)` is called
- **THEN** no identity that appears in `train_df` also appears in `calib_df`

#### Scenario: Falls back to random split when groups are too small
- **WHEN** the dataset is too small for group-aware splitting (fewer than 2 species groups)
- **THEN** a simple random 80/20 split is returned without raising an error

### Requirement: Feature column detection
The system SHALL provide `get_feature_cols(df) -> List[str]` that returns the names of all numeric feature columns in a pair DataFrame, and `ensure_feature_cols(df, feature_cols) -> pd.DataFrame` that fills missing columns with zeros.

#### Scenario: Feature cols excludes metadata columns
- **WHEN** `get_feature_cols(df)` is called on a pair DataFrame with metadata columns (`i`, `j`, `species`, `is_same`, `prob`)
- **THEN** none of those metadata columns appear in the returned list
