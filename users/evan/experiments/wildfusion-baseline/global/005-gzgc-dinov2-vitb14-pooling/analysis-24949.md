[94m[1m| [0m[90m Glob     [0musers/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/proposal.md
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/results.md
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-all-first_tr0.8_val0.5_seed0_bbox_timing.json
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-all-first_tr0.8_val0.5_seed0_bbox.json
# Analysis: Global Baseline (GZGC, DINOv2-ViT-B/14 Pooling Sweep)

## Summary
The experiment looks incomplete: results.md still marks the sweep as pending, and the latest results JSON is a single bbox run with token_source=all, token_reduce=first. Without the auto/auto baseline or the full sweep, the hypothesis about pooling improvements over auto/auto cannot be evaluated yet.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.4248 | Latest JSON is `tok-all-first` with `use_bbox=true`. |
| ECE | 0.0480 | Same run; isotonic calibration, k=1. |
| Delta vs auto/auto | N/A | Auto/auto baseline not present in the attached results. |

## Observations
- Only one configuration appears in the latest results JSON; it is bbox-enabled and not the stated baseline.
- results.md still indicates the sweep is pending and contains no filled-in quantitative comparisons.
- No evidence yet of a +1 point accuracy gain over auto/auto.

## Confounders
- Missing auto/auto baseline and the rest of the pooling sweep prevents any comparison or hypothesis verdict.
- Single seed run, as noted in the proposal, limits stability claims.

## Next Steps
- Run or locate the auto/auto baseline JSON for both bbox and non-bbox.
- Aggregate all pooling sweep results to identify best accuracy per bbox setting and compute deltas.
- Update `results.md` with completed metrics, then reassess the hypothesis.
