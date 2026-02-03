## 1. CLI + defaults
- [x] 1.1 Add a `--use-bbox` flag to CLI commands (`knn`, `fusion`, `tune-mu`) and plumb it through Luigi tasks.
- [x] 1.2 Update the default `--data-root` (CLI + `BaseTask`) to `~/scratch/animalclef`.
- [x] 1.3 Update help text and docs (`users/evan/README.md`, `users/evan/wildfusion-baseline-checklist.md`, experiment templates) to mention the bbox toggle and new default root.

## 2. Bbox preprocessing
- [x] 2.1 Load COCO annotations from `whaleshark.coco/annotations/instances_train2020.json` and `gzgc.coco/annotations/instances_train2020.json` when `--use-bbox` is enabled.
- [x] 2.2 Enforce bbox coverage for every image in the selected split; fail with a clear error if any bbox is missing.
- [x] 2.3 Apply bbox cropping in dataset construction for feature extraction, similarity, tuning, and WildFusion evaluation; keep other datasets on full-image loading.
