# Analysis: Local Baseline (GZGC, Local Matcher Column Sweep)

## Summary
The latest run (LG-ALIKED) shows a clear accuracy gain over the global-only baseline, which supports the “local matcher helps” part of the hypothesis. The experiment is still incomplete (other locals + all not run), so the “all > any single” claim is not yet testable. Calibration (ECE) slightly worsened.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.9624 | +0.0602 vs baseline 0.9023 (+6.02 pp) from `.../p-megaL384_c-megadescriptor-l-384_aliked-lightglue_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json` |
| ECE | 0.0552 | +0.0037 vs baseline 0.0515 (slightly worse calibration) |

## Observations
- Latest JSON is LG-ALIKED; no results recorded yet in `.../results.md`.
- Accuracy jump is large relative to the >=1.0 pp success criterion.
- ECE increases slightly despite higher accuracy.

## Confounders
- Single seed only; no variance estimates.
- Only one local matcher run so far; “all” and other locals missing.
- `mu_map` is empty in the JSONs, suggesting local tuning may not have been applied.

## Next Steps
- Run remaining local columns (LG-DISK, LG-SP, LoFTR, all) and update `users/evan/experiments/wildfusion-baseline/local/002-gzgc-local-locals/results.md`.
- Compare “all” against best single local and compute deltas vs baseline.
- If calibration remains worse, consider recalibration or local-specific `mu` tuning.
