# Analysis: Local Baseline (GZGC, Local Matcher Column: None)

## Summary
Baseline run completed and yields top-1 0.9023 with ECE 0.0515. This establishes the global-only reference point but does not yet test competitiveness against local matchers, so the hypothesis remains unconfirmed.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.9022556391 | Global-only (priority = `megadescriptor-l-384`), B=300, bbox enabled |
| ECE | 0.0514702281 | Isotonic calibration |
| ms_per_query | 827.13 | From timing JSON, n_test=266 |

## Observations
- Run uses `megadescriptor-l-384` for both priority and calibrated extractors, `k=1`, `B=300`, `train_ratio=0.8`, `val_ratio_of_test=0.5`, seed 0, bbox enabled.
- Results.md still marks the run as pending, so documentation is out of sync with artifacts.
- No anomalies in timing; total wall time ~358s.

## Confounders
- Single seed only; no variance estimate.
- No baseline delta available because this run defines the baseline.
- Hypothesis requires comparison to local matcher columns; not yet executed here.

## Next Steps
- Update `users/evan/experiments/wildfusion-baseline/local/009-gzgc-local-none/results.md` with the metrics from the JSON.
- Compare against local matcher sweeps (same split/seed/B) to assess competitiveness.
- Optionally run the DINOv2 priority variant referenced in the proposal for table parity.
