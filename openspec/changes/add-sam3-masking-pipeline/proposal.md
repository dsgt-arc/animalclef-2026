# Change: Add SAM3 mask precompute pipeline

## Why
We need a SAM3 segmentation pipeline that uses text+box prompts to generate masks for WhaleSharkID and GiraffeZebraID, based on the benchmark that showed box+text performing best. These masks will support masked re-identification experiments in the WildFusion baseline.

## What Changes
- Add a SAM3 mask precompute CLI that runs text+box prompts for WhaleSharkID and GiraffeZebraID.
- Define dataset-specific prompt mapping and an `auto` prompt key for consistent outputs, including multi-prompt text for GZGC (`giraffe`, `zebra`).
- Write mask PNGs, overlay previews, and per-mask score logs to dataset-scoped directories for downstream WildFusion use.

## Impact
- Affected specs: new `generate-sam3-masks` capability
- Affected code: new SAM3 precompute tool under `users/evan/tools/` plus shared utilities for prompt selection and output paths
