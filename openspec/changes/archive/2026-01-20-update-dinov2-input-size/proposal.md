# Change: Align DINOv2 preprocessing with model input size

## Why
The WildFusion Slurm job fails during calibration because the DINOv2 timm models assert an input resolution of 518 x 518 while the baseline resizes DINOv2 inputs to 512. The Hugging Face model card for `timm/vit_base_patch14_dinov2.lvd142m` lists 518 x 518 and recommends using `timm.data.resolve_model_data_config`/`timm.data.create_transform`, so the baseline needs to match those settings.

## What Changes
- Replace the hard-coded 512 resize for DINOv2 extractors and pipelines with timm-resolved evaluation transforms so the model receives its configured resolution and normalization.
- Apply the same DINOv2 preprocessing in both feature extraction and WildFusion similarity pipelines.
- Update documentation to note DINOv2 artifacts must be regenerated after the preprocessing change.

## Impact
- Affected specs: wildfusion-baseline (new)
- Affected code: `users/evan/src/wildfusion_baseline/extractors.py`, `users/evan/src/wildfusion_baseline/pipelines.py`, `users/evan/README.md`
- Operational: cached DINOv2 features/similarity artifacts from 512px preprocessing are no longer comparable.
