## ADDED Requirements

### Requirement: Model registry in `animalclef.models`
The system SHALL provide a `get_model(model_type: str, config: PipelineConfig) -> nn.Module` function that loads and returns a ready-to-use model in eval mode. Supported model types SHALL include `"miewid"` and `"megadescriptor"` variants matching the original script.

#### Scenario: Model returned in eval mode
- **WHEN** `get_model("megadescriptor-b-224", config)` is called
- **THEN** the returned module has `training == False` and is on `config.device`

#### Scenario: Unknown model type raises
- **WHEN** `get_model("unknown-model", config)` is called
- **THEN** a `ValueError` is raised listing supported model types

### Requirement: Model wrapper classes
The system SHALL provide `MiewIDWrapper` and `MegaDescriptorWrapper` as importable classes in `animalclef.models` that normalize outputs to unit vectors matching the original script wrappers.

#### Scenario: MegaDescriptor output is unit-normalized
- **WHEN** a `MegaDescriptorWrapper` forward pass is called on a batch of images
- **THEN** each output vector has L2 norm of 1.0 (within float32 tolerance)

### Requirement: Transform factory
The system SHALL provide a `get_global_transform(model_type: str, image_size: int) -> T.Compose` function that returns the preprocessing pipeline appropriate for each backbone.

#### Scenario: Transform produces correct tensor size
- **WHEN** `get_global_transform("megadescriptor-b-224", 224)(pil_image)` is called
- **THEN** the output tensor has shape `(3, 224, 224)`

### Requirement: Model instance caching
`get_model` SHALL cache model instances by `model_type` within a process so that calling it twice with the same type returns the same object without reloading weights.

#### Scenario: Second call returns cached instance
- **WHEN** `get_model("megadescriptor-b-224", config)` is called twice
- **THEN** both calls return the same Python object (identity check passes) and weights are loaded only once
