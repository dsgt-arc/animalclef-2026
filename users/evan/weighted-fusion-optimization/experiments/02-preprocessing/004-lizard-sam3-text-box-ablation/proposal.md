# Proposal: 004-salamander-sam3-text-box-ablation

**Status**: proposed
**Created**: 2026-03-03
**Author**: evan

## Hypothesis

Applying SAM3 preprocessing with the fixed `salamander-seg/01-masks` prompt/cleanup profile to `SalamanderID2025` will reduce background noise and increase cluster cohesion versus the raw-control A0 setup.

## Background

The current preprocessing module in `src/` already supports on-the-fly SAM3 preprocessing. This rerun checks whether the fixed `salamander-seg/01-masks` prompt/cleanup profile helps when the non-preprocessing stack is matched to experiment `005`.

This ablation targets `SalamanderID2025` with standard train/test metadata available for validation and test diagnostics.

## Method

### Sweep Settings

1. `control-raw`: Salamander-only raw control (`default_mode=none`)
2. `salamander-sam3-mask-crop-text-box`: `SalamanderID2025` uses SAM3 `mask_crop` with the fixed `01-masks` prompt/cleanup profile

Both runs are Salamander-only and keep the rest of the stack fixed to the same raw-local control used in `005`:

- `wt_aliked_lg`
- `kornia_keynet_adalam`
- no Salamander spot-local masking
- equal-average fusion with rank-normalized local channels

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`; nested tuning enabled |
| Compute | 1x GPU, SLURM array `0-1`, up to ~12 hours for SAM3 + local matching rerun |
| Dependencies | `animalclef_pipeline`, `transformers` (SAM3), MegaDescriptor, wildlife-tools, Kornia |
| Code | `src/animalclef_pipeline/preprocess/segment.py`, `src/animalclef_pipeline/preprocess/__init__.py`, `src/animalclef_pipeline/config.py`, `src/animalclef_pipeline/match/wildlife_backend.py`, `src/animalclef_pipeline/match/kornia_backend.py` |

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

- On-the-fly SAM3 plus local matching is expensive; this sweep is still intended to isolate preprocessing impact rather than tune local channels.
