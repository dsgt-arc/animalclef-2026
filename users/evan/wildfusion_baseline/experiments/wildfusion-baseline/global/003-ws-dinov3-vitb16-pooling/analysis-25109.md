# Analysis: Global Baseline (WhaleSharkID, DINOv3-ViT-B/16 Pooling Sweep)

## Summary
Pooling choice clearly matters; prefix/first improves top-1 accuracy by +4.58 pp (no bbox) and +2.90 pp (bbox) over auto/auto, supporting the hypothesis. Calibration stays flat across sweeps, so gains are accuracy-driven. Latest JSON is timing-only (reg/first + bbox) and does not include metrics.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy (best, no bbox) | 0.2641 (26.41%) | prefix/first; +4.58 pp vs auto/auto |
| Top-1 accuracy (best, bbox) | 0.2626 (26.26%) | prefix/first; +2.90 pp vs auto/auto |
| Top-1 accuracy (baseline, no bbox) | 0.2183 (21.83%) | auto/auto baseline |
| Top-1 accuracy (baseline, bbox) | 0.2336 (23.36%) | bbox boosts baseline by +1.53 pp vs no bbox |
| ECE (range, no bbox) | 0.044002–0.044021 | essentially flat |
| ECE (range, bbox) | 0.043999–0.044017 | essentially flat |

## Observations
- Prefix token pooling (prefix/first) is the top performer in both bbox modes.
- Bbox improves the auto/auto baseline, but best no-bbox still edges best bbox by ~0.15 pp.
- reg/first and patch-reg/first consistently underperform (worst tied).
- Latest JSON (`..._tok-reg-first_..._bbox_timing.json`) only reports timing for reg/first with bbox; no accuracy/ECE in that file.

## Confounders
- Single split/seed; variance across splits is unknown.
- Timing metadata mixes worker counts (8 vs 32), so runtime comparisons are unreliable.
- Only k=1 + isotonic calibration tested; pooling may interact with other settings.

## Next Steps
- Re-run prefix/first and prefix/avg with multiple seeds to validate gains.
- Carry prefix/first into fusion baselines and compare against auto/auto.
- Normalize worker counts before comparing timing across runs.
