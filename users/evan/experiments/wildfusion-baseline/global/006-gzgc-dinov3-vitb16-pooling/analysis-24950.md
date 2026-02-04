[94m[1m| [0m[90m Glob     [0m{"path":".","pattern":"users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/*"}
[94m[1m| [0m[90m Glob     [0m{"path":".","pattern":"users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/**/*.json"}
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/proposal.md
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/results.md
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-reg-first_tr0.8_val0.5_seed0_bbox_timing.json
[96m[1m| [0m[90m Read     [0musers/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-reg-first_tr0.8_val0.5_seed0_bbox.json
# Analysis: Global Baseline (GZGC, DINOv3-ViT-B/16 Pooling Sweep)

## Summary
The hypothesis remains untested because only a single pooling configuration result is present (reg/first with bbox), and the sweep/baseline comparisons are missing. With no auto/auto baseline or non-bbox runs, we cannot assess whether pooling improves accuracy or calibration.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.3609 | `token_source=reg`, `token_reduce=first`, bbox enabled; no baseline to compare |
| ECE | 0.0481 | Same run; calibration quality looks reasonable but isolated |

## Observations
- Results in `results.md` are still placeholders, indicating the sweep was not completed.
- Only one JSON with metrics is available; timing JSON suggests the run completed cleanly and quickly.
- The available run uses bbox cropping; no non-bbox counterpart exists to gauge bbox impact.

## Confounders
- Missing auto/auto baseline and most pooling variants prevents any delta analysis.
- Single seed and single config are insufficient to confirm pooling effects.
- Results.md indicates the experiment is incomplete.

## Next Steps
- Run the full pooling sweep for both bbox and non-bbox, including the auto/auto baseline.
- Populate `results.md` with baseline, best pooling, and deltas vs baseline.
- If a candidate wins, repeat with another seed to confirm stability.
