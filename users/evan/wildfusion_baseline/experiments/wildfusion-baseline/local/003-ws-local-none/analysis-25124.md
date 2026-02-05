# Analysis: Local Baseline (WhaleSharkID, Local Matcher Column: None)

## Summary
Run artifacts are present and include accuracy/ECE, but `results.md` still says pending, so the hypothesis can’t be evaluated against local matchers yet. The global-only baseline achieved 0.6397 top-1 accuracy with 0.0621 ECE on the specified split; no comparative deltas are available.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.6397 | From results JSON; no baseline delta (this is baseline) |
| ECE | 0.0621 | From results JSON; isotonic calibration |
| k | 1 | Config in results JSON |
| B | 300 | Shortlist budget |
| Split | 0.8/0.5, seed 0 | Train ratio 0.8, val ratio of test 0.5 |
| BBox | true | BBox enabled |

## Observations
- Metrics exist in `users/evan/experiments/wildfusion-baseline/local/003-ws-local-none/artifacts/p-megaL384_c-megadescriptor-l-384_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json`, despite `results.md` marking the run as pending.
- Timing JSON shows calibration and inference dominate runtime (fit calibration ~133s, inference ~247s), total ~388s wall.

## Confounders
- Single seed; no variance estimate.
- No local matcher comparison yet, so “competitive” can’t be assessed.
- Results documentation is out of sync with artifacts, which can lead to reporting errors.

## Next Steps
- Update `users/evan/experiments/wildfusion-baseline/local/003-ws-local-none/results.md` with the recorded metrics and verdict.
- Run local matcher columns and compute deltas vs this baseline.
- Optional per proposal: run the DINOv2 priority (`dinov2-vitl14`) to reproduce the Table 4 row.
