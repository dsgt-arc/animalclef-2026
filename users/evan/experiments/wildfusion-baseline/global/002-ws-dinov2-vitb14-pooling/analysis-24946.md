# Analysis: Global Baseline (WhaleSharkID, DINOv2-ViT-B/14 Pooling Sweep)

## Summary
The full pooling sweep is complete and does not support the hypothesis: the best non-bbox configuration (patch/max, tied with all/max) improves accuracy by only +0.15 percentage points, and bbox runs show no improvement over the auto/auto baseline. Calibration is effectively unchanged across poolings, while the patch/first reduction is a clear failure case that sharply reduces accuracy.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Baseline accuracy (auto/auto, no bbox) | 0.2427 | 24.27% |
| Baseline accuracy (auto/auto, bbox) | 0.2427 | 24.27% |
| Best accuracy (patch/max, no bbox) | 0.2443 | +0.0015 vs baseline (+0.15 pp) |
| Best accuracy (bbox) | 0.2427 | No improvement; multiple configs tie baseline |
| Worst accuracy (patch/first, bbox) | 0.1450 | -0.0977 vs baseline (-9.77 pp) |
| ECE range (no bbox) | 0.043998 to 0.044010 | Nearly flat |
| ECE range (bbox) | 0.043990 to 0.044005 | Nearly flat |

## Observations
- Accuracy is largely flat across poolings; gains are well below the +1 pp success threshold.
- Bbox cropping does not change accuracy for the baseline, and does not unlock better poolings.
- The patch/first reduction consistently collapses accuracy, suggesting it should be avoided.

## Confounders
- Single seed only; split variance is unknown.
- Timing metadata shows different worker counts for bbox vs non-bbox runs, which affects timing comparisons.
- DINOv2 is not re-id tuned, likely limiting overall accuracy regardless of pooling.

## Next Steps
- Try a stronger backbone (DINOv2 ViT-L/14 or MegaDescriptor) and repeat the pooling test.
- Add another seed or split to validate the stability of the flat pooling effect.
- Investigate why patch/first performs so poorly (token selection or implementation issue).
