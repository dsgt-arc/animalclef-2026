# Results: 004-salamander-sam3-text-box-ablation

**Date Completed**: pending
**Author**: evan

## Summary

Pending rerun with the same non-preprocessing stack as `005` raw-local-control (`wt_aliked_lg` + `kornia_keynet_adalam`), so only Salamander preprocessing differs.

**Verdict**: inconclusive

## Sweep Table

| Setting | Salamander preprocessing mode | Runtime (s) | Salamander test clusters | Salamander test singletons | Salamander singleton rate | Largest cluster share | Weighted ARI | Weighted Pairwise F1 | Weighted BCubed F1 | Notes |
|---------|-------------------------------|-------------|--------------------------|----------------------------|--------------------------|-----------------------|--------------|----------------------|--------------------|-------|
| control-raw | `none` | pending | pending | pending | pending | pending | pending | pending | pending | Raw control with the same local stack as experiment 005 |
| salamander-sam3-mask-crop-text-box | `sam3_mask_crop` | pending | pending | pending | pending | pending | pending | pending | pending | SAM3 fixed `01-masks` profile on Salamander only |

## Analysis

To be filled after run completion.

Expected comparison source:
- `experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts/control-raw/summary.json`
- `experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts/lizard-sam3-mask-crop-text-box/summary.json`

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts/slurm-*.out` |
| Run outputs | `experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts/{control-raw,lizard-sam3-mask-crop-text-box}` |
| Job ID | pending (not submitted) |

## Next Steps

- [ ] Submit `train.sbatch`
- [ ] Extract Salamander test cluster diagnostics from `summary.json` and `SalamanderID2025/clusters.csv`
- [ ] Compare weighted validation aggregates to ensure no collateral regression
- [ ] Decide whether SAM3 should be promoted to default Salamander preprocessing
