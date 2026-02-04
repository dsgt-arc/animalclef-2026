## Context
WildFusion baseline experiments currently support bbox cropping but have no segmentation-mask pipeline. SAM3 masks can suppress background pixels and reduce spurious local matches. For WhaleSharkID and GZGC, using dataset bboxes to black out background pixels before prompt-only inference reduces false positives without relying on box prompts. SAM3 checkpoint access is gated and requires a newer CUDA/PyTorch stack, so mask generation is best handled as an external precompute step.

## Goals / Non-Goals
- Goals:
  - Enable mask-based preprocessing for global and local pipelines using precomputed masks.
  - Make mask configuration visible in artifacts for experiment tracking.
  - Keep SAM3 runtime outside the core pipeline to avoid dependency conflicts.
  - Keep preprocessing tools loosely coupled so other image preprocessing experiments can share the same cache contract.
- Non-Goals:
  - Training or fine-tuning SAM3.
  - On-the-fly SAM3 inference inside Luigi tasks.

## Decisions
- Decision: Consume precomputed masks from a cache directory instead of invoking SAM3 at runtime.
  - Alternatives considered: Inline SAM3 inference (rejected due to dependency and hardware constraints).
- Decision: Provide a standalone SAM3 precompute tool under `users/evan/tools/` that runs outside the WildFusion runtime and Luigi tasks.
  - Alternatives considered: Integrate mask generation into Luigi tasks (rejected to avoid heavyweight dependencies in the main pipeline).
- Decision: Use bbox blackout before prompt-only inference; fall back to text-only without blackout when bboxes are missing.
  - Alternatives considered: Box prompts only (rejected because text prompts provide better semantic filtering).
- Decision: Use a single binary mask per image (union of instances) for masking/cropping.
  - Alternatives considered: Per-instance selection by score (more complex, higher tuning overhead).
- Decision: Select the first prompt that meets a score threshold; if none meet it, fall back to the best-available prompt and optionally retry with a lower detection threshold.
- Decision: Disallow simultaneous `--use-bbox` and `--mask-source` to avoid mask/bbox coordinate mismatch
.
## SAM3 Precompute Notes
- The SAM3 image predictor example notebook builds the model with `build_sam3_image_model` and `bpe_simple_vocab_16e6.txt.gz`, then uses `Sam3Processor` to run text prompts (`set_text_prompt`) and box prompts (`add_geometric_prompt`) on a single image with `plot_results` for inspection.
- The SAM3 batched inference example notebook builds `Datapoint` inputs with `add_text_prompt`, applies `ComposeAPI` transforms (resize to 1008, normalize), collates via `collate_fn_api`, runs the model, and postprocesses masks with `PostProcessImage`.
- For preprocessing, export a binary union mask per image (logical OR across instances) and write it to `<data_root>/processed/<dataset_slug>/masks/sam3/<mask_prompt>/<relative_image_path>.png`.
- The precompute tool should batch requests for efficiency and apply bbox blackout when COCO annotations are available.
- COCO `[x, y, w, h]` bboxes should be converted to `[x1, y1, x2, y2]` with ~5% padding to capture full animal extent.

Example: single-image text prompt (from the image predictor notebook)
```python
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model(bpe_path=bpe_path)
processor = Sam3Processor(model, confidence_threshold=0.5)
state = processor.set_image(image)
state = processor.set_text_prompt(state=state, prompt="animal")
```

Example: batched inference (from the batched inference notebook)
```python
datapoint = create_empty_datapoint()
set_image(datapoint, image)
query_id = add_text_prompt(datapoint, "animal")
datapoint = transform(datapoint)

batch = collate([datapoint], dict_key="dummy")["dummy"]
batch = copy_data_to_device(batch, torch.device("cuda"), non_blocking=True)
output = model(batch)
processed_results = postprocessor.process_results(output, batch.find_metadatas)
```

## Risks / Trade-offs
- Mask quality varies by prompt and dataset; poor masks could hurt performance.
- Precompute step adds storage and workflow overhead; caching is required for reproducibility.
- SAM3 dependencies (PyTorch/CUDA) remain optional but required for mask generation runs.

## Migration Plan
1. Add CLI/task flags and dataset wrapper for masks.
2. Generate SAM3 masks offline and store under the cache path.
3. Run A/B comparisons: bbox vs mask vs baseline.

## Open Questions
- Default prompt strategy for SAM3 (generic "animal" vs species-specific).
- Whether to support prompt lists per dataset (single prompt vs multi-prompt union masks).
- Mask file format support beyond PNG (e.g., NPY for speed).

## References
- https://github.com/facebookresearch/sam3/blob/main/examples/sam3_image_predictor_example.ipynb
- https://github.com/facebookresearch/sam3/blob/main/examples/sam3_image_batched_inference.ipynb
- https://github.com/facebookresearch/sam3 (README, Examples section)
