# Proposal: 002-b-sweep

**Status**: proposed
**Created**: 2026-02-20
**Author**: evan

## Hypothesis

Using a smaller local shortlist (`retrieval.b`) will reduce runtime, but too small a value will hurt clustering recall and increase singleton clusters. A mid-range value should be the best tradeoff.

## Background

The AnimalCLEF 2025 winning approach uses top-`B` global candidate pruning before local matching. This codebase now supports `retrieval.b`, so we want to quantify the speed/quality tradeoff on salamanders.

## Method

### Approach

Run salamander-only experiments with the same settings, varying only `retrieval.b`.

### Sweep Values

- `b=25`
- `b=50`
- `b=100`

### Setup

| Component | Details |
|-----------|---------|
| Data | `AnimalCLEF2026`, `SalamanderID2025` only |
| Compute | 1 GPU, 8 CPU cores, 4h walltime, SLURM array |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch` for array sweep.
2. Parse per-run `diagnostics.json` and logs.
3. Compare runtime, ARI, pairwise recall/F1, singleton rate.

### Variables

- **Independent**: `retrieval.b`
- **Dependent**: runtime, ARI, pairwise F1/recall, cluster-size distribution
- **Controlled**: model, dataset, thresholds grid, random seed, channels

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | validation clustering agreement |
| Pairwise F1 | edge-level quality |
| Pairwise Recall | merge coverage |
| # Singleton clusters | over-segmentation proxy |
| Stage runtime | compute cost |

### Baseline

`experiments/salamander/001-salamander-only` with `b=50` (and now RANSAC disabled).

### Success Criteria

- **Confirm if**: one sweep setting improves recall/singleton rate at acceptable runtime.
- **Reject if**: all settings collapse quality or runtime savings are negligible.

## Limitations

- Results may still be constrained by missing segmentation preprocessing.
- Metrics are validation-driven and may not map perfectly to hidden test quality.
