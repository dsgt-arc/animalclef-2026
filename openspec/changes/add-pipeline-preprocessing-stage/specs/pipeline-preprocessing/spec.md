## ADDED Requirements

### Requirement: Optional preprocessing stage
The pipeline SHALL support an optional image preprocessing stage between dataset metadata loading and downstream feature extraction / local matching.

#### Scenario: Preprocessing disabled
- **WHEN** a species configuration does not define any preprocessing steps
- **THEN** the pipeline uses raw dataset images and the DAG shape remains unchanged.

#### Scenario: Preprocessing enabled
- **WHEN** a species configuration defines one or more preprocessing steps
- **THEN** the pipeline materializes preprocessed images for the requested species and split before feature extraction or local matching consumes them.

### Requirement: Shared preprocessed image cache
The preprocessing stage SHALL write a manifest that maps each source image to its preprocessed image path so multiple downstream stages can reuse the same cached outputs.

#### Scenario: Feature extraction and matching share cache
- **WHEN** preprocessing is enabled for a split
- **THEN** global feature extraction and local matching both consume the same cached preprocessed image files rather than recomputing preprocessing independently.

### Requirement: Config-driven preprocessing registry
The pipeline SHALL configure preprocessing through ordered step specifications in YAML and SHALL reject unknown preprocessing operations with a clear error.

#### Scenario: Unknown preprocessing op
- **WHEN** a config step uses an unsupported `op`
- **THEN** the pipeline fails with an error that names the unsupported op.

### Requirement: Conditional upscaling operation
The preprocessing registry SHALL include an `upscale` operation that can increase image size only when an image is below a configured shorter-side threshold.

#### Scenario: Image below threshold is upscaled
- **WHEN** an `upscale` step is configured with `min_shorter_side=128` and an image has shorter side 64
- **THEN** the preprocessing stage upsamples the image while preserving aspect ratio so the shorter side becomes 128.

#### Scenario: Image already large enough is unchanged
- **WHEN** an `upscale` step is configured with `min_shorter_side=128` and an image has shorter side 256
- **THEN** the preprocessing stage leaves the image dimensions unchanged.
