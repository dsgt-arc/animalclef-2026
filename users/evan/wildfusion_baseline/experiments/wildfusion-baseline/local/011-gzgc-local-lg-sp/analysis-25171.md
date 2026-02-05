# Analysis: Local Baseline (GZGC, Local Matcher Column: LG-SP)

## Summary
Run completed for LG-SP with isotonic calibration and bbox enabled. Accuracy is high (98.12%), but baseline metrics from `local/009-gzgc-local-none` are not in the attached files, so the >=1.0 pp improvement criterion can’t be verified. Verdict remains inconclusive on hypothesis support.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.9812 | From results JSON; baseline missing so delta unknown |
| ECE | 0.0544 | From results JSON; baseline missing so delta unknown |
| ms/query | 2550.06 | From timing JSON `meta.ms_per_query` |

## Observations
- Calibration dominates runtime (`fit_calibration` ~12,456s of ~13,140s total wall time).
- No tuned mu (`tuned_mu_path: null`, `mu_map: {}`); defaults used.
- LG-SP uses `superpoint-lightglue` alongside `megadescriptor-l-384` with isotonic calibration.

## Confounders
- Baseline results for `local/009-gzgc-local-none` absent in provided files, blocking delta and hypothesis check.
- Single seed (seed 0) only; no variance estimate.
- B=300 shortlist may mask local matcher differences.

## Next Steps
- Pull baseline metrics from `local/009-gzgc-local-none` and compute deltas for accuracy/ECE.
- If delta >= 1.0 pp, mark hypothesis supported; otherwise reject.
- Optional: run a second seed or tuned mu to confirm stability.
