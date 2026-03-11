# Proposal: 004-lizard-sam3-text-box-ablation

**Status**: proposed
**Created**: 2026-03-03
**Author**: evan

## Hypothesis

Applying SAM3 preprocessing with the fixed `salamander-seg/01-masks` prompt/cleanup profile to `SalamanderID2025` will reduce background noise and increase cluster cohesion versus the raw-control A0 setup.

## Background

The current preprocessing module in `src/` already supports on-the-fly SAM3 preprocessing. This experiment checks whether the fixed `salamander-seg/01-masks` prompt/cleanup profile helps the current global-only Salamander baseline.

This ablation targets `SalamanderID2025` with standard train/test metadata available for validation and test diagnostics.

## Method

### Sweep Settings

1. `control-raw`: Salamander-only raw control (`default_mode=none`)
2. `lizard-sam3-mask-crop-text-box`: `SalamanderID2025` uses SAM3 `mask_crop` with the fixed `01-masks` prompt/cleanup profile

Both runs are Salamander-only and keep the rest of the A0 MegaDescriptor setup fixed.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`; nested tuning enabled |
| Compute | 1x GPU, SLURM array `0-1`, up to ~8 hours for SAM3 run |
| Dependencies | `animalclef_pipeline`, `transformers` (SAM3), MegaDescriptor |
| Code | `src/animalclef_pipeline/preprocess/segment.py`, `src/animalclef_pipeline/preprocess/__init__.py`, `src/animalclef_pipeline/config.py` |

### Evaluation

Primary (`SalamanderID2025`):
- `n_clusters_test`
- `n_singletons_test`
- `singleton_rate_test`
- largest cluster share

Secondary:
- Salamander validation deltas versus the raw control
- Runtime impact versus control

### Success Criteria

- **Confirm if**: Salamander cluster profile is less degenerate (fewer giant-component failures and healthier singleton/component balance) without weighted regressions.
- **Reject if**: Salamander profile is unchanged or worse and runtime overhead is not justified.

## Limitations

- On-the-fly SAM3 is expensive; this sweep is intended as a feasibility and clustering-impact check.
