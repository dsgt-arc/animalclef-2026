# Results: 003-salamander-sam3-mask-crop-ablation

**Date Completed**: pending
**Author**: evan

## Summary

Rerun prepared on 2026-03-04 with clean artifacts and four matched Salamander-only settings.

**Verdict**: inconclusive

## Sweep Table

| Setting | Salamander preprocessing mode | Runtime (s) | Salamander ARI | Salamander Pairwise F1 | Salamander BCubed F1 | Salamander test clusters | Salamander test singletons | Salamander singleton rate | Notes |
|---------|-------------------------------|-------------|----------------|------------------------|----------------------|-------------------------|----------------------------|--------------------------|-------|
| control-raw | `none` | pending | pending | pending | pending | pending | pending | pending | No segmentation (raw baseline) |
| salamander-sam3-mask-crop | `sam3_masked_rgb` | pending | pending | pending | pending | pending | pending | pending | Segment -> black background -> direct resize |
| salamander-sam3-mask-crop-square-pad | `sam3_masked_rgb_square_pad` | pending | pending | pending | pending | pending | pending | pending | Segment -> black background -> crop-to-mask -> square pad |
| salamander-sam3-mask-crop-square-pad-fullframe | `sam3_masked_rgb_square_pad_fullframe` | pending | pending | pending | pending | pending | pending | pending | Segment -> black background -> full-frame square pad |

## Analysis

To be filled after run completion.

Expected comparison source:
- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/control-raw/summary.json`
- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/salamander-sam3-mask-crop/summary.json`
- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/salamander-sam3-mask-crop-square-pad/summary.json`
- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/salamander-sam3-mask-crop-square-pad-fullframe/summary.json`

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/slurm-*.out` |
| Run outputs | `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/{control-raw,salamander-sam3-mask-crop,salamander-sam3-mask-crop-square-pad,salamander-sam3-mask-crop-square-pad-fullframe}` |
| Job ID | pending (not submitted) |

## Next Steps

- [ ] Generate random before/after grids with `python experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualize_salamander_segmentation.py`
- [ ] Submit `train.sbatch` when ready
- [ ] Populate Salamander metric deltas for all four settings
- [ ] Decide whether to keep one of `sam3_masked_rgb_square_pad` or `sam3_masked_rgb_square_pad_fullframe`
