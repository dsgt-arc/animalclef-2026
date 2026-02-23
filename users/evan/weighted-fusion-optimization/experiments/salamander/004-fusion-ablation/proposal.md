# Proposal: 004-fusion-ablation

**Status**: proposed
**Created**: 2026-02-20
**Author**: evan

## Hypothesis

Learned bagging fusion (`powell_linear`) outperforms WildFusion-style averaging on salamander clustering when using the same calibrated channel inputs.

## Background

The AnimalCLEF 2025 winner report emphasizes weighted bagging after calibration. This experiment compares that approach against averaging-based fusion to verify gains in this codebase.

## Method

### Approach

Run three fusion settings:

1. `avg-single-aliked`: closest to classic WildFusion baseline (global + one local channel, fixed 0.5/0.5 average).
2. `avg-multi`: same multi-channel inputs as bagging, but equal-average fusion.
3. `bagging-multi`: same multi-channel inputs, learned bagging weights (`powell_linear`).

All runs keep RANSAC collector disabled for stability.

### Setup

| Component | Details |
|-----------|---------|
| Data | `AnimalCLEF2026`, `SalamanderID2025` only |
| Compute | 1 GPU, 8 CPU cores, 4h walltime, SLURM array |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/main.py`, `src/animalclef_pipeline/fusion.py` |

### Procedure

1. Submit `train.sbatch`.
2. Collect `diagnostics.json` and run logs for each setting.
3. Compare ARI, pairwise recall/F1, singleton count, and runtime.

### Variables

- **Independent**: `fusion.method`, `fusion.optimize_alpha`, local channel set
- **Dependent**: validation metrics, cluster structure, runtime
- **Controlled**: dataset, retrieval settings, seed, clustering grids

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | clustering agreement on validation split |
| Pairwise F1 / Recall | edge-level quality and merge coverage |
| B-cubed F1 | assignment quality |
| Singleton clusters | over-segmentation proxy |
| Runtime | compute cost |

### Baseline

`avg-single-aliked` as a WildFusion-style baseline.

### Success Criteria

- **Confirm if**: `bagging-multi` improves ARI and/or recall/singleton behavior over averaging settings.
- **Reject if**: weighted bagging provides no measurable gain.

## Limitations

- `avg-single-aliked` approximates the original baseline but does not replicate every historical training detail.
- Segmentation is still absent, so absolute metrics may remain capped.
