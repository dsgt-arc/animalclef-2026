## ADDED Requirements

### Requirement: Dataset loading via `animalclef.data`
The system SHALL provide a `load_dataset(config: PipelineConfig)` function that returns an `AnimalCLEF2026` dataset loaded from `config.root_dir`, wrapping the `wildlife_datasets` loader.

#### Scenario: Load dataset from root dir
- **WHEN** `load_dataset(config)` is called with a valid `config.root_dir`
- **THEN** it returns an `AnimalCLEF2026` instance with `metadata` accessible as a DataFrame

### Requirement: DataLoader construction
The system SHALL provide a `make_loader(dataset, config: PipelineConfig)` function that builds a `torch.utils.data.DataLoader` with batch size, num_workers, pin_memory, persistent_workers, and prefetch_factor from config.

#### Scenario: DataLoader respects config batch size
- **WHEN** `make_loader(dataset, config)` is called with `config.global_batch_size=32`
- **THEN** the returned DataLoader yields batches of size 32

### Requirement: Species split utilities
The system SHALL provide a `split_by_species(metadata: pd.DataFrame)` function that returns a dict mapping species name to a sub-DataFrame, and a `get_train_test_split(metadata, species)` function returning `(train_df, test_df)` for a given species.

#### Scenario: Split covers all species
- **WHEN** `split_by_species(metadata)` is called
- **THEN** the union of all sub-DataFrames equals the full metadata and no rows are dropped

#### Scenario: Train/test split by split column
- **WHEN** `get_train_test_split(metadata, "SeaTurtleID2022")` is called
- **THEN** `train_df` contains only rows where `split == "train"` and `test_df` only `split == "test"` for that species

### Requirement: Image transform utility
The system SHALL provide a `SquarePad` transform class that pads images to a square aspect ratio before resizing, matching the original script's behavior.

#### Scenario: Square pad preserves aspect ratio
- **WHEN** `SquarePad()(image)` is called on a non-square PIL image
- **THEN** the output image is square and the original content is centered with gray padding
