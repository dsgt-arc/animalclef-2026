# Results: Local Baseline (GZGC, Local Matcher Column: None)

**Date Completed**: 2026-02-03
**Author**: evan

## Summary

Run completed. This records the global-only baseline (None) for GZGC.
Baseline: N/A (this is the baseline).

**Verdict**: baseline recorded; competitiveness not evaluated

## Observations

### Quantitative

| Metric | Baseline | Result | Delta |
|--------|----------|--------|-------|
| Top-1 accuracy | N/A (baseline) | 0.9023 | N/A |
| ECE | N/A (baseline) | 0.0515 | N/A |

### Qualitative

- Isotonic calibration with `megadescriptor-l-384`, k=1, B=300, bbox enabled.
- Runtime dominated by calibration (~131s) and inference (~220s), total ~358s wall.

## Analysis

The global-only baseline achieves 0.9023 top-1 accuracy with 0.0515 ECE on the
0.8/0.5 split (seed 0). This establishes the reference point, but no local
matcher deltas are available yet.

### Confounders

- Single seed; no variance estimate.
- No local matcher comparison yet, so competitiveness is untested.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `users/evan/experiments/wildfusion-baseline/local/009-gzgc-local-none/artifacts/` |
| Results JSON | `users/evan/experiments/wildfusion-baseline/local/009-gzgc-local-none/artifacts/p-megaL384_c-megadescriptor-l-384_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json` |
| Timing JSON | `users/evan/experiments/wildfusion-baseline/local/009-gzgc-local-none/artifacts/p-megaL384_c-megadescriptor-l-384_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox_timing.json` |
| Checkpoints | N/A |
| Weights | N/A |
| Job ID | TBD |

## Next Steps

- [ ] Run local matcher columns and compute deltas vs this baseline.
- [ ] Optional: swap priority to `dinov2-vitl14` to reproduce the Table 4 row.

**Leads to**: fusion baselines
