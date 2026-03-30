# Proposal: 003-salamander-sam3-mask-crop-ablation

**Status**: proposed
**Created**: 2026-03-01
**Updated**: 2026-03-04
**Author**: evan

## Hypothesis

For rectangular salamander photos, preserving salamander geometry after SAM3 masking should improve clustering quality relative to direct square resize.

This rerun isolates three SAM3 variants against a raw control:

1. `none` (raw baseline, no segmentation)
2. `sam3_masked_rgb` (segment -> black background -> direct resize)
3. `sam3_masked_rgb_square_pad` (segment -> black background -> crop-to-mask -> square pad -> resize)
4. `sam3_masked_rgb_square_pad_fullframe` (segment -> black background -> full-frame square pad -> resize)

## Background

Salamander images can include substantial background noise and variable subject scale. The pipeline supports on-the-fly SAM3 preprocessing with fixed text prompts and black-background masking. This experiment separates the effect of:

- segmentation itself,
- aspect-ratio distortion from direct square resize,
- crop-before-pad versus full-frame pad behavior.

This rerun now keeps the same local stack as `005-salamander-spot-baseline-comparison` raw-local-control so preprocessing is the only intended variable:

- `wt_aliked_lg`
- `kornia_keynet_adalam`
- equal-average fusion with rank-normalized uncalibrated local channels

## Method

### Sweep Settings (Rerun)

1. `control-raw`: `dataset_modes` unset (`default_mode=none`)
2. `salamander-sam3-mask-crop`: `dataset_modes.SalamanderID2025=sam3_masked_rgb`
3. `salamander-sam3-mask-crop-square-pad`: `dataset_modes.SalamanderID2025=sam3_masked_rgb_square_pad`
4. `salamander-sam3-mask-crop-square-pad-fullframe`: `dataset_modes.SalamanderID2025=sam3_masked_rgb_square_pad_fullframe`

All runs are Salamander-only and keep all other settings matched.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`; nested tuning enabled |
| Compute | 1x GPU, SLURM array `0-3`, up to ~12 hours each with local matching enabled |
| Dependencies | `animalclef_pipeline`, MegaDescriptor, Transformers SAM3, wildlife-tools, Kornia |
| Code | `src/animalclef_pipeline/preprocess/segment.py`, `src/animalclef_pipeline/embed/pipeline.py`, `src/animalclef_pipeline/match/wildlife_backend.py`, `src/animalclef_pipeline/match/kornia_backend.py` |

### Evaluation

Primary:
- Salamander validation `ari_selected`
- Salamander validation `pairwise_f1`
- Salamander validation `bcubed_f1`

Secondary:
- Salamander test cluster profile changes (`n_clusters_test`, singleton rate, largest cluster share)

### Success Criteria

- **Confirm if**: one of the square-pad variants improves Salamander validation quality and/or reduces over-fragmentation versus both `raw` and `masked_rgb`.
- **Reject if**: no clear Salamander gain.

## Limitations

- This rerun keeps local matching fixed so the remaining intended changes are Salamander preprocessing and segmentation geometry.
