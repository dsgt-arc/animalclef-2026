# Analysis: Local Baseline (GZGC, Local Matcher Column: LG-DISK)

## Summary
The run completed and produced accuracy/ECE metrics, but the hypothesis can’t be confirmed because the baseline values from `local/009-gzgc-local-none` are not included in the attached files. Based on the available artifacts, the result is best labeled inconclusive until deltas are computed.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.9474 | From results JSON; 252/266 correct |
| ECE | 0.0556 | Isotonic calibration |
| ms per query | 2463.6 | From timing JSON |
| Total wall time (s) | 11936.9 | Includes calibration/inference |

## Observations
- Results JSON confirms LG-DISK + megadescriptor-l-384 with k=1, B=300, bbox enabled, seed 0.
- Calibration dominates runtime (fit_calibration ~11276s vs inference ~655s).
- `results.md` is still marked pending, so no recorded deltas or verdict.

## Confounders
- Baseline metrics are not present in the attached files, so delta vs `local/009-gzgc-local-none` can’t be computed here.
- Single-seed run; results may be noisy.
- `tuned_mu_path` is null and `mu_map` empty; uses default `mu=0.5`.

## Next Steps
- Populate `users/evan/experiments/wildfusion-baseline/local/010-gzgc-local-lg-disk/results.md` with these metrics.
- Pull baseline metrics from `local/009-gzgc-local-none` and compute deltas to evaluate the >=1.0 pp accuracy criterion.
- Consider a second seed or a tuned `mu` sweep if deltas are borderline.
