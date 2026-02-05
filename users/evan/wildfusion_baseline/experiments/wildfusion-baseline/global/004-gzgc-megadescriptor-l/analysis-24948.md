# Analysis: Global Baseline (GZGC, MegaDescriptor-L-384)

## Summary
The bbox variant shows a massive accuracy jump versus the non-bbox run, while ECE stays roughly flat. This supports the hypothesis that bbox crops materially shift accuracy, but calibration gains are minimal. Comparison to the paper baseline is still missing, so competitiveness vs the published global baseline is unconfirmed.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy (no bbox) | 0.3195 | From `.../ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json` |
| Top-1 accuracy (bbox) | 0.9173 | +0.5977 vs no bbox |
| ECE (no bbox) | 0.04816 | From same JSON as no bbox accuracy |
| ECE (bbox) | 0.04976 | +0.00160 vs no bbox |

## Observations
- Bbox cropping yields a very large absolute accuracy gain; this is the dominant outcome of the sweep.
- ECE changes are negligible; bbox does not materially improve calibration in this run.
- `results.md` still marks the run as pending, so the experiment documentation is out of sync with actual outputs.

## Confounders
- Single seed only; results may be unstable across splits.
- Paper baseline number for GZGC is not recorded here, so “competitive with WildFusion baseline” is not yet validated.
- Potential dependency on bbox quality/coverage is not measured.

## Next Steps
- Update `users/evan/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/results.md` with the JSON metrics.
- Add the paper baseline value (if available) and compute delta vs that baseline.
- Run at least 2–3 additional seeds to confirm the bbox uplift and calibration stability.
