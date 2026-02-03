## ADDED Requirements
### Requirement: DINOv2 model-specific preprocessing
The wildfusion-baseline pipelines SHALL use the model-specific evaluation transforms resolved by timm for DINOv2 extractors to match the model's required input resolution and normalization.

#### Scenario: DINOv2 transform from timm config
- **WHEN** a pipeline or feature extractor uses `dinov2-vits14`, `dinov2-vitb14`, or `dinov2-vitl14`
- **THEN** the pipeline MUST apply the transform produced by `timm.data.resolve_model_data_config` and `timm.data.create_transform`, resulting in the model's configured image size (518 x 518 for `vit_*_patch14_dinov2`).

#### Scenario: Other model preprocessing remains unchanged
- **WHEN** a non-DINOv2 extractor is selected
- **THEN** the pipeline MUST preserve the existing preprocessing defaults for that model family.
