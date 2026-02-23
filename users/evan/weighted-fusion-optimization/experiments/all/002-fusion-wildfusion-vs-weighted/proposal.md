# Proposal: 002-fusion-wildfusion-vs-weighted

**Status**: proposed
**Created**: 2026-02-22
**Author**: evan

## Hypothesis

Weighted fusion (`powell_linear`) improves ARI over WildFusion-style averaging when using the same multi-channel local evidence.

## Background

WildFusion combines calibrated pipelines by averaging, while the 2025 winning approach reports gains from weighted score aggregation optimized with Powell.  
This experiment compares those fusion choices directly in the current clustering pipeline.

## Method

### Approach

Run three all-dataset configs:

1. `wildfusion-base`: average fusion with one classic local channel (`wt_aliked_lg`) and MegaDescriptor global branch.
2. `wildfusion-average-multi`: equal-average fusion with full local channel stack.
3. `weighted-bagging-multi`: same full channel stack, but learned weights (`powell_linear`).

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Compute | 1 GPU, 8 CPU cores, SLURM array (3 tasks) |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/fusion.py`, `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch`.
2. Collect `diagnostics.json` and `summary.json` for each run.
3. Compare ARI and cluster statistics by dataset.

### Variables

- **Independent**: `fusion.method`, channel set, global baseline branch
- **Dependent**: per-dataset ARI, pairwise F1, B-cubed F1, cluster counts
- **Controlled**: retrieval settings, preprocessing, seed, backend

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | primary clustering metric |
| Pairwise F1 | edge-level quality |
| B-cubed F1 | assignment-level cluster quality |
| #Singletons | over-segmentation indicator |

### Baseline

`wildfusion-base` config in this sweep.

### Success Criteria

- **Confirm if**: `weighted-bagging-multi` improves ARI on most labeled datasets vs both average-fusion configs.
- **Reject if**: weighted fusion has no consistent ARI gain.

## Limitations

- `wildfusion-base` mirrors averaging behavior but is not an exact reproduction of every historical training detail.
- Runtime may differ due channel-count differences, not only fusion method.
