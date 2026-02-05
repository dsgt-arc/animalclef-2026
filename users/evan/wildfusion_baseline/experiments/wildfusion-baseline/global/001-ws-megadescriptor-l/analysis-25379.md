[0m
> build · gpt-5.2-codex[0m

[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/proposal.md
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/results.md
[0m✱ [0mGlob "**/*.json"[90m in users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l · 4 matches[0m
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json
# Analysis: Global Baseline (WhaleSharkID, MegaDescriptor-L-384)

## Summary
BBox cropping clearly improves top-1 accuracy (~+10.2 pp) while slightly worsening calibration (ECE +0.0012), supporting the hypothesis that bbox affects both accuracy and calibration. Competitiveness with the WildFusion paper baseline remains unverified because a WhaleSharkID-specific baseline value isn’t recorded.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy (no bbox) | 0.5435 | From `...seed0.json` |
| Top-1 accuracy (bbox) | 0.6458 | From `...seed0_bbox.json` |
| Top-1 accuracy delta | +0.1023 | Bbox - no bbox |
| ECE (no bbox) | 0.0466 | From `...seed0.json` |
| ECE (bbox) | 0.0478 | From `...seed0_bbox.json` |
| ECE delta | +0.0012 | Slightly worse with bbox |
| Eval wall time (no bbox) | 1.5405 s | From `results.md` |
| Eval wall time (bbox) | 1.4843 s | From `results.md` |

## Observations
- BBox cropping provides a substantial accuracy gain with negligible runtime impact.
- Calibration degrades slightly with bbox, suggesting the lift comes from retrieval quality rather than better-calibrated scores.
- Split sizes and settings match the intended WildFusion protocol (train 0.8, val ratio 0.5 of test).

## Confounders
- Paper baseline for WhaleSharkID isn’t recorded; the success criterion (+/- 5 points) can’t be evaluated.
- Single seed/split; variance across splits unknown.
- Worker count mismatch: SLURM script says 8 workers, timing metadata reports 32.

## Next Steps
- Add WhaleSharkID-specific baseline numbers from the WildFusion paper (or document that they’re unavailable).
- Run at least one additional seed/split to confirm the bbox gain.
- Verify worker count and, if mismatched, re-run timing with the intended config.
