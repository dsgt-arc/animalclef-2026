# Change: Align WildFusion baseline preprocessing with dataset annotations

## Why
Baseline accuracy on WhaleSharkID is below the paper target and experiment 001 (MegaDescriptor-L-384 kNN) landed ~7.7 points low. Both WhaleSharkID and GiraffeZebraID (GZGC) provide COCO annotations with bounding boxes, so preprocessing parity likely diverges because the pipeline always uses full images. We need a CLI toggle to opt into bbox cropping for these datasets and to align the default data root with `~/scratch/animalclef` (symlinked at `data/`).

## What Changes
- Add a `--use-bbox` CLI toggle to enable bbox cropping for WhaleSharkID and GiraffeZebraID runs.
- Load COCO bbox annotations from `whaleshark.coco/annotations/instances_train2020.json` and `gzgc.coco/annotations/instances_train2020.json` when bbox cropping is enabled.
- Require bbox annotations for every image when `--use-bbox` is set, while leaving other datasets on full-image preprocessing.
- Change the default `--data-root` to `~/scratch/animalclef` (symlinked at `data/`) and update docs/examples accordingly.

## Impact
- Affected specs: wildfusion-baseline (new)
- Affected code: `users/evan/src/wildfusion_baseline/cli/*.py`, `users/evan/src/wildfusion_baseline/tasks/*`, `users/evan/src/wildfusion_baseline/tasks/base.py`
- Affected docs/templates: `users/evan/README.md`, `users/evan/wildfusion-baseline-checklist.md`, experiment templates
- Operational: WhaleSharkID and GZGC runs can enable bbox-cropped preprocessing via CLI
