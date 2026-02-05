# Analysis: Local Baseline (WhaleSharkID, Local Matcher Column: LG-SP)

## Summary
Run produced metrics for LG-SP, but baseline values are not included in the attached files, so the hypothesis can’t be confirmed yet. Preliminary top-1 accuracy is 77.71% with ECE 0.0565; verdict remains inconclusive until compared to `local/003-ws-local-none`.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.7771 (77.71%) | From `.../artifacts/p-megaL384_c-megadescriptor-l-384_sp-lg_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json` |
| ECE | 0.05647 | Same results JSON |

## Observations
- Results JSON is present and looks complete (bbox enabled, k=1, B=300, isotonic calibration).
- `results.md` is still marked pending, so the experiment record hasn’t been updated.

## Confounders
- Baseline metrics and delta are missing from attached files, blocking hypothesis evaluation.
- Single seed only, as noted in the proposal.

## Next Steps
- Populate `users/evan/experiments/wildfusion-baseline/local/005-ws-local-lg-sp/results.md` with the metrics and verdict.
- Locate baseline results for `local/003-ws-local-none` and compute accuracy/ECE deltas.
- Run additional seeds or repeat to reduce variance if the delta is near the 1.0 pp threshold.
