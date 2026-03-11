# Proposal: 002-lynx-crop-black-ablation

**Status**: proposed
**Created**: 2026-03-01
**Author**: evan

## Hypothesis

Applying `crop_black` preprocessing to `LynxID2025` only (while keeping other datasets raw) may benefit further from global embedding TTA (`hflip`, `vflip`, `hflip+vflip`), improving Lynx validation clustering quality versus both raw-control and crop-black-only A0 baselines.

## Background

The Lynx subset often includes large black borders and small subject footprint. The existing `crop_black` transform removes outer black borders by thresholding non-black pixels, cropping to the detected bounding box, then padding to square. This preserves aspect ratio while making the lynx occupy more of the final model input view.

We want to measure this effect directly against the current A0 MegaDescriptor baseline settings.

## Method

### Sweep Settings

1. `control-raw`: all datasets use raw preprocessing (`none`), TTA off
2. `lynx-crop-black`: `dataset_modes.LynxID2025=crop_black`, TTA off
3. `lynx-crop-black-tta-hflip`: Lynx `crop_black` + `global.tta_hflip=true`, `global.tta_vflip=false`
4. `lynx-crop-black-tta-vflip`: Lynx `crop_black` + `global.tta_hflip=false`, `global.tta_vflip=true`
5. `lynx-crop-black-tta-hflip-vflip`: Lynx `crop_black` + `global.tta_hflip=true`, `global.tta_vflip=true`

All other settings remain fixed to the `001-baseline-megadescriptor-a0` structure.

### Setup

| Component | Details |
|-----------|---------|
| Data | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`; nested tuning enabled |
| Compute | 1x GPU, SLURM array `0-4`, ~3.5 hours each |
| Dependencies | `animalclef_pipeline`, MegaDescriptor (`hf-hub:BVRA/MegaDescriptor-L-384`) |
| Code | `src/animalclef_pipeline/preprocess/crop.py`, `src/animalclef_pipeline/preprocess/__init__.py`, `src/animalclef_pipeline/embed/pipeline.py` |

### Evaluation

Primary:
- Lynx validation `ari_selected`
- Lynx validation `pairwise_f1`
- Lynx validation `bcubed_f1`

Secondary:
- Cross-dataset weighted validation deltas
- Lynx test cluster profile changes (`n_clusters_test`, singleton rate, largest cluster share)

### Success Criteria

- **Confirm if**: a Lynx crop-black + TTA variant improves Lynx validation ARI/Pairwise/BCubed versus `lynx-crop-black` while avoiding material weighted-metric regression.
- **Reject if**: TTA adds runtime and weighted regressions without a robust Lynx quality gain.

## Limitations

- `TexasHornedLizards` has no local train labels, so there is no validation metric for that subset.
- This is a global-only ablation; findings may differ with local matching enabled.
