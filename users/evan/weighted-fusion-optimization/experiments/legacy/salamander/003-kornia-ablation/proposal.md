# Proposal: 003-kornia-ablation

**Status**: proposed
**Created**: 2026-02-20
**Author**: evan

## Hypothesis

At least one Kornia matcher channel improves salamander clustering quality (ARI / pairwise recall / singleton rate) relative to wildlife-tools-only local matching.

## Background

Kornia channels are expensive. We need to verify whether they add measurable value for salamander re-identification in this clustering setup.

## Method

### Approach

Run the same salamander pipeline while varying only the Kornia channel set:

1. no Kornia
2. KeyNet + AdaLAM only
3. DISK + AdaLAM only
4. both Kornia channels

All runs keep RANSAC collector disabled for stability.

### Setup

| Component | Details |
|-----------|---------|
| Data | `AnimalCLEF2026`, `SalamanderID2025` only |
| Compute | 1 GPU, 8 CPU cores, 4h walltime, SLURM array |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch`.
2. Collect `diagnostics.json` from each run directory.
3. Compare ARI, pairwise recall/F1, singleton count, and runtime.

### Variables

- **Independent**: `local.kornia_channels`
- **Dependent**: validation metrics, predicted cluster shape, runtime
- **Controlled**: dataset, retrieval, calibration, fusion method, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | clustering agreement on validation split |
| Pairwise F1 / Recall | edge-level quality and merge coverage |
| B-cubed F1 | assignment quality |
| Singleton clusters | over-segmentation proxy |
| Stage runtime | compute cost |

### Baseline

`no-kornia` config in this sweep (wildlife-tools channels only).

### Success Criteria

- **Confirm if**: at least one Kornia setup improves recall/singleton behavior at acceptable runtime cost.
- **Reject if**: Kornia channels do not improve quality or are too expensive for marginal gains.

## Limitations

- Results are salamander-specific and may not transfer to other species.
- Missing segmentation preprocessing can still cap overall quality.
