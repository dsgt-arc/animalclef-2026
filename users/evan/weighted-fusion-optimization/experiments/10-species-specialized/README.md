# Species Specialized Experiments

This folder tracks species-specific pipelines that go beyond the shared generic pipeline.

## Scope

- Lynx view handling, UV or canonical texture ideas
- Salamander photo-type splits, spot/body pipelines, and canonicalization
- Sea turtle head-vs-shell or view-specific matching
- Texas horned lizard pure-discovery pattern matching

## Current Materialized Proposal

- `001-salamander-orientation-canonicalization`: metadata-driven Salamander pose normalization plan anchored to the current `008` winner. The phase-1 `src/` support is implemented, and the experiment now includes runnable discovery/CV launcher scripts.
- `002-salamander-raw-plus-spot-geometry`: Salamander-specific raw ALIKED plus `spot_constellation` / `spot_delaunay` discovery and CV plan, anchored to the current reviewed `008` `tta-vflip` winner.
- `003-salamander-anchor-challengers`: species-specialized home for the reviewed `SAL-08` anchor plus the remaining `rawavg` Salamander challenger carried forward for confirmation.
- `004-salamander-proof-ladder`: compact Salamander proof pack that pins the audited ladder checkpoints used as species-specialized reference anchors.
- `005-salamander-squarepad-all-keypoints-geometry-weighted`: Salamander square-pad weighted-fusion follow-up that combines all keypoint-based wildlife-tools and Kornia channels plus spot geometry under `platt` + `agglo`, with Powell and higher-budget random-simplex weight search variants.

## Typical Questions

- What is the best custom method for each species?
- Which species justify separate pipelines?
- Can custom features be fused back into the shared system?

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and keep one species or one narrow idea per experiment.
