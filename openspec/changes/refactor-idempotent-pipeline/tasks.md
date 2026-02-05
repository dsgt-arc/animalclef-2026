## 1. Add idempotency to data preparation
- [x] 1.1 In `prepare_czechlynx()`, skip images where `{name}_rgb.png` and `{name}_mask.png` already exist in the output directory
- [x] 1.2 Log skipped vs processed counts
- [x] 1.3 Add `--force` flag to override skip behavior

## 2. Merge inference and UV extraction into single pass
- [x] 2.1 Create unified `lynx-infer` CLI command that runs Fauna inference once and outputs meshes, poses, renders, AND UV textures per image
- [x] 2.2 Add skip logic: if all output files for an image already exist, skip it
- [x] 2.3 Log skipped vs processed counts and estimated time remaining
- [x] 2.4 Add `--force` flag to override skip behavior
- [x] 2.5 Deprecate separate `lynx-inference` and `lynx-extract-uv` commands (or keep as aliases)

## 3. Update SLURM jobs
- [x] 3.1 Simplify `phase1_inference.sbatch` to two stages: prepare → infer
- [x] 3.2 Document re-submit workflow for partial failures

## 4. Testing
- [x] 4.1 Test that re-running prepare on existing outputs skips all images
- [x] 4.2 Test that re-running infer on existing outputs skips all images
- [x] 4.3 Test that `--force` flag re-processes existing outputs
- [x] 4.4 Test that partial outputs (e.g., mesh exists but UV doesn't) trigger re-processing for that image
