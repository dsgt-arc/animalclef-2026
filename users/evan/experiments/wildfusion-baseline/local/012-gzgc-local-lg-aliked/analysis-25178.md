[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/local/012-gzgc-local-lg-aliked/proposal.md
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/local/012-gzgc-local-lg-aliked/results.md
[94m[1m| [0m[90m Glob     [0musers/evan/experiments/wildfusion-baseline/local/012-gzgc-local-lg-aliked
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/local/012-gzgc-local-lg-aliked/artifacts/p-megaL384_c-megadescriptor-l-384_aliked-lightglue_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json
[94m[1m| [0m[90m Glob     [0musers/evan/experiments/wildfusion-baseline/local/009-gzgc-local-none
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/local/009-gzgc-local-none/artifacts/p-megaL384_c-megadescriptor-l-384_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json
# Analysis: Local Baseline (GZGC, Local Matcher Column: LG-ALIKED)

## Summary
LG-ALIKED local column shows a strong accuracy gain over the global-only baseline, supporting the hypothesis (>=1.0 pp improvement). Calibration (ECE) is slightly worse.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.9624 | Baseline 0.9023, +0.0602 (+6.02 pp) |
| ECE | 0.0552 | Baseline 0.0515, +0.0037 |

## Observations
- Accuracy jump is large and comfortably clears the success criterion.
- ECE drift is modest but in the wrong direction.
- `results.md` is still “Pending run” despite artifacts existing.

## Confounders
- Single-seed run only (seed 0).
- Mu grid not tuned (`mu_map` empty, `mu_default` 0.5).
- Shortlisting budget B=300 may shape local gains.

## Next Steps
- Update `users/evan/experiments/wildfusion-baseline/local/012-gzgc-local-lg-aliked/results.md` with the metrics and deltas.
- Run additional seeds to validate stability of the +6 pp gain.
- Try `tune-mu` for the local matcher to see if ECE improves without losing accuracy.
- Compare against other local columns from the sweep for context.
