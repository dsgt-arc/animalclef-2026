# Change: Refactor pipeline stages to be idempotent and resumable

## Why
The current Phase 1 pipeline runs prepare, inference, and UV extraction as a monolithic sequence in a single SLURM job. If inference crashes at image 30,000 of 39,760, all work is lost. Additionally, inference and UV extraction both independently call `fauna.infer()` per image, doubling GPU time. Pipeline stages should be idempotent — like Luigi tasks, each stage checks for existing outputs and skips completed work.

## What Changes
- Each CLI command (`lynx-prepare`, `lynx-inference`, `lynx-extract-uv`) SHALL skip images whose output files already exist
- Merge `lynx-inference` and `lynx-extract-uv` into a single pass that runs Fauna inference once per image and produces meshes, poses, renders, AND UV textures together
- SLURM jobs can be safely re-submitted after partial failure without re-processing completed images

## Impact
- Affected specs: `wildfusion-baseline`
- Affected code:
  - `users/anthony/experiments/002-lynx-texture-stitching/src/lynx_stitching/cli.py` — merge inference + UV extraction, add skip logic
  - `users/anthony/experiments/002-lynx-texture-stitching/src/lynx_stitching/data/prepare.py` — add skip logic
  - `users/anthony/experiments/002-lynx-texture-stitching/jobs/phase1_inference.sbatch` — simplify to two stages (prepare + infer)
