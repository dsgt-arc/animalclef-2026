## Context
The WildFusion baseline already supports loading SAM3 masks from a dataset-scoped cache, but there is no pipeline to generate those masks. A prior SAM3 benchmarking script showed that combining text prompts with bounding box prompts outperformed text-only or box-only prompting for WhaleSharkID. We need a repeatable pipeline that produces masks and overlays for WhaleSharkID and GiraffeZebraID so masked re-identification experiments can run consistently.

## Goals / Non-Goals
- Goals:
  - Provide a SAM3 mask precompute CLI that runs text+box prompts for WhaleSharkID and GiraffeZebraID.
  - Use dataset-specific prompt defaults with an `auto` prompt key.
  - Emit mask PNGs, overlay previews, and score logs in stable, dataset-scoped paths.
- Non-Goals:
  - Altering WildFusion matching logic beyond consuming precomputed masks.
  - Supporting text-only or box-only prompt baselines in this pipeline.
  - Automating downstream evaluation metrics in the precompute step.

## Decisions
- Use Hugging Face Transformers `Sam3Model` + `Sam3Processor` for inference, with FP16 on CUDA when available and FP32 on CPU otherwise.
- Use the existing WildFusion cache contract: `<data_root>/processed/<dataset_slug>/masks/sam3/<mask_prompt>/` with `mask_prompt=auto` for default dataset prompts.
- Prompt mapping:
  - WhaleSharkID -> `whale shark`
  - GiraffeZebraID -> multi-prompt text list [`giraffe`, `zebra`] passed in a single SAM3 call per image (per the SAM3 examples), with a fallback to a user-specified prompt list.
- For each image, compute instance masks for all prompted boxes and write a single binary mask that unions all instances.
- Write overlays under `<data_root>/scratch/sam3_overlays/<dataset_slug>/<mask_prompt>/` using a translucent mask overlay and optional box outlines.
- Append per-mask metadata to `scores.jsonl` (image path, bbox, prompt text, score, mask area, runtime).
- Skip images with existing mask outputs unless `--overwrite` is set.

## Risks / Trade-offs
- SAM3 model access is gated on Hugging Face; missing access tokens will block runs. Mitigation: document login requirements and detect missing access early.
- SAM3 inference is expensive; full-dataset runs will be slow. Mitigation: support resume, batch sizing, and configurable image limits.
- Union masks may include multiple animals in multi-instance images, which could dilute re-id focus. Mitigation: log per-box scores and revisit per-instance masks if needed.

## Migration Plan
- Additive change only: introduce the precompute tool and documentation. No migration required for existing outputs.

## Open Questions
- Should we store per-annotation masks alongside the union mask to enable instance-specific matching later?
- Do we want to include alternate prompt variants (e.g., scientific names) in the default `auto` prompt set?
