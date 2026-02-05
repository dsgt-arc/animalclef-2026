# Results: Local Baseline (WhaleSharkID, Local Matcher Column: LG-ALIKED)

**Date Completed**: 2026-02-03
**Author**: evan

## Summary

Run completed. This records the LG-ALIKED column for WhaleSharkID.
Baseline: `local/003-ws-local-none`.

**Verdict**: supported (large accuracy gain)

## Observations

### Quantitative

| Metric | Baseline | Result | Delta |
|--------|----------|--------|-------|
| Top-1 accuracy | 0.6397 | 0.7786 | +0.1389 |
| ECE | 0.0621 | 0.0559 | -0.0062 |

### Qualitative

- Adds `aliked-lightglue` to the global priority `megadescriptor-l-384`.
- Calibration time dominates runtime (~11808s), with inference ~1076s; total ~12891s wall.

## Analysis

LG-ALIKED improves top-1 accuracy by +13.89 pp over the global-only baseline and
slightly improves calibration (ECE -0.0062). This exceeds the >=1.0 pp success
criterion.

### Confounders

- Single seed; no variance estimate.
- Shortlisting budget B=300 may affect local matcher impact vs other settings.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `users/evan/experiments/wildfusion-baseline/local/006-ws-local-lg-aliked/artifacts/` |
| Results JSON | `users/evan/experiments/wildfusion-baseline/local/006-ws-local-lg-aliked/artifacts/p-megaL384_c-megadescriptor-l-384_aliked-lightglue_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json` |
| Timing JSON | `users/evan/experiments/wildfusion-baseline/local/006-ws-local-lg-aliked/artifacts/p-megaL384_c-megadescriptor-l-384_aliked-lightglue_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox_timing.json` |
| Checkpoints | N/A |
| Weights | N/A |
| Job ID | TBD |

## Next Steps

- [ ] Run at least one additional seed to validate the gain.
- [ ] Compare against other local columns from the sweep for consistency.

**Leads to**: fusion baselines
