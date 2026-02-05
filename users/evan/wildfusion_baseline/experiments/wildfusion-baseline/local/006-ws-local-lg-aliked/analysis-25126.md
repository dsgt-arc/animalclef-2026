# Analysis: Local Baseline (WhaleSharkID, Local Matcher Column: LG-ALIKED)

## Summary
LG-ALIKED shows a clear accuracy lift over the global-only baseline and slightly better calibration, so the hypothesis is supported. The improvement is large (+13.89 pp), well above the 1.0 pp threshold. Results are present in the JSON but `results.md` is still marked pending.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.7786 | Baseline 0.6397; delta +0.1389 (+13.89 pp) |
| ECE | 0.0559 | Baseline 0.0621; delta -0.0062 |

## Observations
- JSON results indicate a strong gain, but `results.md` is stale (still “Pending run” and “inconclusive”).
- Calibration improves slightly alongside accuracy with identical split/seed/B settings.

## Confounders
- Single-seed run (seed=0) limits confidence in stability.
- Shortlisting budget B=300 could interact with local matcher efficacy.
- Only one local column tested here; no cross-column consistency check yet.

## Next Steps
- Update `users/evan/experiments/wildfusion-baseline/local/006-ws-local-lg-aliked/results.md` with the metrics and verdict.
- Run 2–4 additional seeds to confirm stability and compute mean/CI.
- Compare against other local columns in the sweep for consistency.
