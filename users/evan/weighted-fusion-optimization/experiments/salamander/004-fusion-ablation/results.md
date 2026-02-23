# Results: 004-fusion-ablation

**Date Completed**: 2026-02-20
**Author**: evan

## Summary

Yes. Learned bagging fusion (`powell_linear`) clearly outperformed both averaging baselines, with nearly identical runtime to multi-channel averaging.

**Verdict**: confirmed

## Sweep Table

| Fusion Setting | Channels | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | Runtime (s) | Notes |
|----------------|----------|-----|-------------|------------------|------------|-----------|-------------|-------------|-------|
| avg-single-aliked | global + wt_aliked_lg | 0.1205 | 0.1222 | 0.1679 | 0.8264 | 600 | 557 | 312 | WildFusion-style baseline |
| avg-multi | global + wt + Kornia (equal average) | 0.2323 | 0.2333 | 0.2000 | 0.8100 | 549 | 478 | 902 | channel-parity average |
| bagging-multi | global + wt + Kornia (learned weights) | 0.3771 | 0.3775 | 0.2393 | 0.8611 | 611 | 557 | 917 | winner-style learned bagging |

## Analysis

Bagging wins decisively on quality:

- ARI gain vs `avg-single-aliked`: `+0.2566`
- ARI gain vs `avg-multi`: `+0.1447`
- Pairwise recall gain vs `avg-multi`: `+0.0393`

The runtime difference between `avg-multi` and `bagging-multi` is negligible (`902s` vs `917s`), so quality gains come at almost no additional walltime in this setup.

This strongly supports keeping weighted fusion after calibration, consistent with the AnimalCLEF 2025 winner's bagging-style design.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/004-fusion-ablation/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/004-fusion-ablation/artifacts/*` |
| Job IDs | `26370_0` (avg-single-aliked), `26370_1` (avg-multi), `26370_2` (bagging-multi) |

## Next Steps

- [ ] Promote `powell_linear` bagging as default for salamander and all-dataset experiments.
- [ ] Add fusion robustness checks (multi-start or mild regularization) to reduce occasional channel-weight collapse.

**Leads to**: adopt learned bagging as the standard fusion method and benchmark it on non-salamander datasets.
