# Analysis: Local Baseline (WhaleSharkID, Local Matcher Column: LG-DISK)

## Summary
LG-DISK substantially improves top-1 accuracy over the global-only baseline and slightly improves calibration; the hypothesis is supported with a large margin (>1.0 pp).

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.7786 | Baseline 0.6397, delta +0.1389 (+13.89 pp) |
| ECE | 0.0560 | Baseline 0.0621, delta -0.0061 (lower is better) |

## Observations
- Results JSON shows consistent config with baseline (same priority extractor, split, calibration, B=300, bbox enabled) plus `disk-lightglue` added.
- `results.md` is still marked pending, so documentation lags the actual run.

## Confounders
- Single seed run only.
- Shortlisting budget `B=300` may bias local matcher impact vs other settings.
- Results documentation not updated, so metadata like job ID/timing context is missing.

## Next Steps
- Update `users/evan/experiments/wildfusion-baseline/local/004-ws-local-lg-disk/results.md` with the metrics and deltas.
- Run at least one additional seed to validate the large gain.
- Compare against other local columns from the sweep to check consistency.
