# Analysis: Global Baseline (WhaleSharkID, MegaDescriptor-L-384)

## Summary
BBox cropping clearly boosts top-1 accuracy, but calibration shifts slightly worse; this supports the hypothesis about bbox changing accuracy/calibration, while competitiveness vs the paper baseline can’t be confirmed because no paper baseline numbers are recorded. The split protocol mirrors the WildFusion evaluation setup (closed-set split with the test portion halved for validation).

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy (no bbox) | 0.5435 | From `...seed0.json` |
| Top-1 accuracy (bbox) | 0.6458 | +0.1023 vs no bbox |
| ECE (no bbox) | 0.0466 | From `...seed0.json` |
| ECE (bbox) | 0.0478 | +0.0012 vs no bbox (slightly worse) |
| Total eval wall time (bbox) | 1.48 s | From `..._bbox_timing.json` |

## Observations
- BBox cropping delivers a sizable accuracy gain (~10.2 points) on the same split.
- ECE slightly increases with bbox, so calibration doesn’t improve despite accuracy gains.
- Timing JSON shows the eval is fast (~1.48 s total) and uses n_train=6108, n_val=930, n_test=655.
- Split protocol follows the WildFusion paper: closed-set split, then test -> val/test with a 0.5 ratio.

## Confounders
- Only a single seed; sensitivity to split variance isn’t known.
- “Latest results JSON” is timing-only; metrics come from a separate results JSON file.
- The paper does not state the exact closed-set train/test ratio; this run uses the default 0.8/0.2 from the pipeline.

## Next Steps
- Add the paper baseline numbers (or cite the source) to verify the “within ±5 points” criterion.
- Run another seed or alternate split to validate the bbox gain is stable.
- Confirm whether WildlifeDatasets uses the same train/test ratio as in [13] for WhaleSharkID.
