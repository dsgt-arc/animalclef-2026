# Results: Local Baseline (WhaleSharkID, Local Matcher Column: all, no LoFTR)

**Date Completed**: TBD
**Author**: evan

## Summary

Pending run. This will record the all-lightglue (no LoFTR) column for WhaleSharkID.
Baseline: `local/003-ws-local-none`.

**Verdict**: inconclusive

## Observations

### Quantitative

| Metric | Baseline | Result | Delta |
|--------|----------|--------|-------|
| Top-1 accuracy | TBD | TBD | TBD |
| ECE | TBD | TBD | TBD |

### Qualitative

- Pending run.
- Prior attempt (job 25175) was canceled due to time limit during LoFTR matching.

## Analysis

Pending execution.

### Confounders

- LoFTR removed to stay within walltime; results are for LightGlue-only locals.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `users/evan/experiments/wildfusion-baseline/local/008-ws-local-all/artifacts/` |
| Results JSON | `~/scratch/animalclef/processed/whalesharkid/results_wildfusion` |
| Timing JSON | `~/scratch/animalclef/processed/whalesharkid/*_timing.json` |
| Checkpoints | N/A |
| Weights | N/A |
| Job ID | 25175 (canceled: time limit) |

## Next Steps

- [ ] Run this column and populate metrics.
- [ ] Compare against `local/003-ws-local-none`.

**Leads to**: fusion baselines
