# Change: Add SAM3 mask-based preprocessing

## Why
WildFusion baseline experiments need a mask-based preprocessing option to test whether SAM3 segmentation (using bbox blackout plus text prompts) improves animal re-identification compared to bbox cropping or no masks in wild imagery.

## What Changes
- Add mask-source and mask-mode options to k-NN and WildFusion CLI/tasks for SAM3 masks.
- Load precomputed SAM3 masks and apply them during dataset image loading.
- Enforce mask coverage and explicit incompatibility with bbox cropping.
- Record mask configuration in timing metadata and output filenames.
- Document SAM3 precompute guidance using Meta-provided notebook examples.
- Add a standalone SAM3 mask precompute tool that runs batched inference with text prompts and bbox blackout from dataset annotations, writing union masks to the cache layout.

## Usage Guidance
- Use the batched inference flow with text prompts and bbox blackout when COCO annotations are available (WhaleSharkID, GZGC). Blacking out outside-bbox pixels reduces false positives while preserving fine mask boundaries.
- Fall back to text-only prompts when bboxes are missing; keep prompts species-specific where possible.
- If no prompt reaches the score threshold, select the best-available prompt and optionally retry with a lower detection threshold.
- The single-image `Sam3Processor` path is best for quick inspection or prompt tuning on one image, not for throughput. For many images, the batched pipeline is more efficient because it amortizes preprocessing and model setup across a batch.
- Keep the precompute tool outside the WildFusion runtime so SAM3 dependencies stay isolated and other preprocessing tools can share the same cache contract.

## Sample Code (Meta Examples)

Single-image text prompt (from `sam3_image_predictor_example.ipynb`):
```python
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model(bpe_path=bpe_path)
processor = Sam3Processor(model, confidence_threshold=0.5)
inference_state = processor.set_image(image)
processor.reset_all_prompts(inference_state)
inference_state = processor.set_text_prompt(state=inference_state, prompt="shoe")
```

Multiple text prompts in a batched datapoint (from `sam3_image_batched_inference.ipynb`):
```python
datapoint1 = create_empty_datapoint()
set_image(datapoint1, img1)
id1 = add_text_prompt(datapoint1, "cat")
id2 = add_text_prompt(datapoint1, "laptop")
```
please 
## Impact
- Affected specs: wildfusion-baseline
- Affected code: `users/evan/src/wildfusion_baseline/cli/`, `users/evan/src/wildfusion_baseline/tasks/`, `users/evan/src/wildfusion_baseline/image_dataset.py`, `users/evan/tools/`
- Data/outputs: new mask cache directory under `processed/<dataset_slug>/masks/sam3/<mask_prompt>/`

## References
- https://github.com/facebookresearch/sam3/blob/main/examples/sam3_image_predictor_example.ipynb
- https://github.com/facebookresearch/sam3/blob/main/examples/sam3_image_batched_inference.ipynb
