# Results: Global Baseline (GZGC, DINOv3-ViT-B/16 Pooling Sweep)

**Date Completed**: 2026-01-27
**Author**: evan

## Summary

Reviewed all 25 token-pooling configs across 2 bbox modes (50 result JSONs + 50 timing JSONs). The best no-bbox config is `cls-meanpatch/avg` at 25.56% (+1.88 pp vs auto/auto). The best bbox config is `cls-reg-meanpatch/avgmax` at 51.88% (+3.38 pp vs bbox auto/auto). Bbox is dominant: auto/auto jumps from 23.68% to 48.50% (+24.81 pp). Calibration is flat (ECE 0.04801 to 0.04815) and median eval time is 1.27 s (no bbox) / 1.30 s (bbox).

**Verdict**: accepted

## Observations

### Quantitative

**No bbox sweep (25 configs)**

| Config | Top-1 accuracy | ECE | Delta vs auto/auto |
|--------|----------------|-----|-------------------|
| auto/auto | 0.2368 (23.68%) | 0.048045 | +0.0000 (+0.00 pp) |
| cls/avg | 0.2331 (23.31%) | 0.048090 | -0.0038 (-0.38 pp) |
| cls/avgmax | 0.2331 (23.31%) | 0.048090 | -0.0038 (-0.38 pp) |
| cls/first | 0.2331 (23.31%) | 0.048090 | -0.0038 (-0.38 pp) |
| cls/max | 0.2331 (23.31%) | 0.048090 | -0.0038 (-0.38 pp) |
| cls-meanpatch/avg | 0.2556 (25.56%) | 0.048079 | +0.0188 (+1.88 pp) |
| cls-meanpatch/avgmax | 0.2444 (24.44%) | 0.048072 | +0.0075 (+0.75 pp) |
| cls-meanpatch/first | 0.2331 (23.31%) | 0.048090 | -0.0038 (-0.38 pp) |
| cls-meanpatch/max | 0.2406 (24.06%) | 0.048038 | +0.0038 (+0.38 pp) |
| cls-reg/avg | 0.2406 (24.06%) | 0.048081 | +0.0038 (+0.38 pp) |
| cls-reg/avgmax | 0.2481 (24.81%) | 0.048072 | +0.0113 (+1.13 pp) |
| cls-reg/first | 0.2331 (23.31%) | 0.048090 | -0.0038 (-0.38 pp) |
| cls-reg/max | 0.2406 (24.06%) | 0.048060 | +0.0038 (+0.38 pp) |
| cls-reg-meanpatch/avg | 0.2519 (25.19%) | 0.048080 | +0.0150 (+1.50 pp) |
| cls-reg-meanpatch/avgmax | 0.2481 (24.81%) | 0.048100 | +0.0113 (+1.13 pp) |
| cls-reg-meanpatch/first | 0.2331 (23.31%) | 0.048090 | -0.0038 (-0.38 pp) |
| cls-reg-meanpatch/max | 0.2368 (23.68%) | 0.048066 | +0.0000 (+0.00 pp) |
| reg/avg | 0.2406 (24.06%) | 0.048035 | +0.0038 (+0.38 pp) |
| reg/avgmax | 0.2105 (21.05%) | 0.048030 | -0.0263 (-2.63 pp) |
| reg/first | 0.2030 (20.30%) | 0.048010 | -0.0338 (-3.38 pp) |
| reg/max | 0.2068 (20.68%) | 0.048024 | -0.0301 (-3.01 pp) |
| patch-reg/avg | 0.2406 (24.06%) | 0.048046 | +0.0038 (+0.38 pp) |
| patch-reg/avgmax | 0.2368 (23.68%) | 0.048086 | +0.0000 (+0.00 pp) |
| patch-reg/first | 0.2030 (20.30%) | 0.048010 | -0.0338 (-3.38 pp) |
| patch-reg/max | 0.2444 (24.44%) | 0.048093 | +0.0075 (+0.75 pp) |

**BBox sweep (25 configs)**

| Config | Top-1 accuracy | ECE | Delta vs auto/auto |
|--------|----------------|-----|-------------------|
| auto/auto | 0.4850 (48.50%) | 0.048089 | +0.0000 (+0.00 pp) |
| cls/avg | 0.5150 (51.50%) | 0.048129 | +0.0301 (+3.01 pp) |
| cls/avgmax | 0.5150 (51.50%) | 0.048129 | +0.0301 (+3.01 pp) |
| cls/first | 0.5150 (51.50%) | 0.048129 | +0.0301 (+3.01 pp) |
| cls/max | 0.5150 (51.50%) | 0.048129 | +0.0301 (+3.01 pp) |
| cls-meanpatch/avg | 0.5113 (51.13%) | 0.048146 | +0.0263 (+2.63 pp) |
| cls-meanpatch/avgmax | 0.5000 (50.00%) | 0.048125 | +0.0150 (+1.50 pp) |
| cls-meanpatch/first | 0.5150 (51.50%) | 0.048129 | +0.0301 (+3.01 pp) |
| cls-meanpatch/max | 0.5075 (50.75%) | 0.048103 | +0.0226 (+2.26 pp) |
| cls-reg/avg | 0.4925 (49.25%) | 0.048107 | +0.0075 (+0.75 pp) |
| cls-reg/avgmax | 0.5150 (51.50%) | 0.048106 | +0.0301 (+3.01 pp) |
| cls-reg/first | 0.5150 (51.50%) | 0.048129 | +0.0301 (+3.01 pp) |
| cls-reg/max | 0.5075 (50.75%) | 0.048086 | +0.0226 (+2.26 pp) |
| cls-reg-meanpatch/avg | 0.4925 (49.25%) | 0.048118 | +0.0075 (+0.75 pp) |
| cls-reg-meanpatch/avgmax | 0.5188 (51.88%) | 0.048097 | +0.0338 (+3.38 pp) |
| cls-reg-meanpatch/first | 0.5150 (51.50%) | 0.048129 | +0.0301 (+3.01 pp) |
| cls-reg-meanpatch/max | 0.4962 (49.62%) | 0.048103 | +0.0113 (+1.13 pp) |
| reg/avg | 0.4173 (41.73%) | 0.048054 | -0.0677 (-6.77 pp) |
| reg/avgmax | 0.4173 (41.73%) | 0.048050 | -0.0677 (-6.77 pp) |
| reg/first | 0.3609 (36.09%) | 0.048055 | -0.1241 (-12.41 pp) |
| reg/max | 0.3835 (38.35%) | 0.048044 | -0.1015 (-10.15 pp) |
| patch-reg/avg | 0.4850 (48.50%) | 0.048088 | +0.0000 (+0.00 pp) |
| patch-reg/avgmax | 0.4887 (48.87%) | 0.048108 | +0.0038 (+0.38 pp) |
| patch-reg/first | 0.3609 (36.09%) | 0.048055 | -0.1241 (-12.41 pp) |
| patch-reg/max | 0.4925 (49.25%) | 0.048112 | +0.0075 (+0.75 pp) |

**ECE ranges**

| Mode | Min ECE | Max ECE |
|------|---------|---------|
| No bbox | 0.048010 | 0.048100 |
| Bbox | 0.048044 | 0.048146 |

### Timing

**Timing summary**

| Mode | Num workers | Total wall min (s) | Total wall median (s) | Total wall max (s) | Calibration median (s) | kNN median (s) | ECE median (s) |
|------|-------------|--------------------|-----------------------|--------------------|------------------------|----------------|----------------|
| No bbox | 8 | 1.0817 | 1.2734 | 1.3000 | 1.1563 | 0.0068 | 0.0607 |
| Bbox | 8 | 1.0949 | 1.3014 | 1.3251 | 1.1874 | 0.0067 | 0.0602 |

**Timing details (no bbox, 25 configs)**

| Config | Total wall (s) | calib_fit_predict (s) | knn_predict (s) | ece (s) | Num workers |
|--------|----------------|-----------------------|-----------------|---------|-------------|
| auto/auto | 1.2985 | 1.1850 | 0.0068 | 0.0597 | 8 |
| cls/avg | 1.2780 | 1.1597 | 0.0070 | 0.0617 | 8 |
| cls/avgmax | 1.2695 | 1.1534 | 0.0069 | 0.0610 | 8 |
| cls/first | 1.2606 | 1.1459 | 0.0075 | 0.0602 | 8 |
| cls/max | 1.2767 | 1.1623 | 0.0066 | 0.0599 | 8 |
| cls-meanpatch/avg | 1.2964 | 1.1767 | 0.0070 | 0.0622 | 8 |
| cls-meanpatch/avgmax | 1.2855 | 1.1661 | 0.0071 | 0.0617 | 8 |
| cls-meanpatch/first | 1.2629 | 1.1490 | 0.0064 | 0.0598 | 8 |
| cls-meanpatch/max | 1.2835 | 1.1679 | 0.0067 | 0.0601 | 8 |
| cls-reg/avg | 1.2743 | 1.1606 | 0.0066 | 0.0597 | 8 |
| cls-reg/avgmax | 1.2785 | 1.1587 | 0.0074 | 0.0617 | 8 |
| cls-reg/first | 1.2667 | 1.1529 | 0.0068 | 0.0598 | 8 |
| cls-reg/max | 1.2606 | 1.1415 | 0.0066 | 0.0615 | 8 |
| cls-reg-meanpatch/avg | 1.2734 | 1.1563 | 0.0066 | 0.0598 | 8 |
| cls-reg-meanpatch/avgmax | 1.2401 | 1.1260 | 0.0064 | 0.0607 | 8 |
| cls-reg-meanpatch/first | 1.2668 | 1.1491 | 0.0070 | 0.0632 | 8 |
| cls-reg-meanpatch/max | 1.2553 | 1.1376 | 0.0069 | 0.0628 | 8 |
| reg/avg | 1.2850 | 1.1663 | 0.0070 | 0.0607 | 8 |
| reg/avgmax | 1.2505 | 1.1352 | 0.0066 | 0.0608 | 8 |
| reg/first | 1.0817 | 0.9684 | 0.0066 | 0.0596 | 8 |
| reg/max | 1.2881 | 1.1687 | 0.0070 | 0.0626 | 8 |
| patch-reg/avg | 1.3000 | 1.1851 | 0.0065 | 0.0603 | 8 |
| patch-reg/avgmax | 1.2784 | 1.1644 | 0.0069 | 0.0599 | 8 |
| patch-reg/first | 1.1106 | 0.9955 | 0.0070 | 0.0618 | 8 |
| patch-reg/max | 1.2370 | 1.1186 | 0.0068 | 0.0625 | 8 |

**Timing details (bbox, 25 configs)**

| Config | Total wall (s) | calib_fit_predict (s) | knn_predict (s) | ece (s) | Num workers |
|--------|----------------|-----------------------|-----------------|---------|-------------|
| auto/auto | 1.3138 | 1.1988 | 0.0067 | 0.0605 | 8 |
| cls/avg | 1.3251 | 1.2033 | 0.0110 | 0.0607 | 8 |
| cls/avgmax | 1.3073 | 1.1952 | 0.0064 | 0.0591 | 8 |
| cls/first | 1.3191 | 1.2025 | 0.0070 | 0.0610 | 8 |
| cls/max | 1.3185 | 1.2025 | 0.0064 | 0.0600 | 8 |
| cls-meanpatch/avg | 1.3204 | 1.1974 | 0.0068 | 0.0617 | 8 |
| cls-meanpatch/avgmax | 1.3062 | 1.1915 | 0.0070 | 0.0600 | 8 |
| cls-meanpatch/first | 1.3013 | 1.1874 | 0.0067 | 0.0596 | 8 |
| cls-meanpatch/max | 1.3017 | 1.1877 | 0.0065 | 0.0602 | 8 |
| cls-reg/avg | 1.3014 | 1.1859 | 0.0072 | 0.0608 | 8 |
| cls-reg/avgmax | 1.2824 | 1.1687 | 0.0066 | 0.0599 | 8 |
| cls-reg/first | 1.3155 | 1.2016 | 0.0065 | 0.0600 | 8 |
| cls-reg/max | 1.2729 | 1.1578 | 0.0065 | 0.0600 | 8 |
| cls-reg-meanpatch/avg | 1.3095 | 1.1942 | 0.0065 | 0.0609 | 8 |
| cls-reg-meanpatch/avgmax | 1.2790 | 1.1629 | 0.0068 | 0.0611 | 8 |
| cls-reg-meanpatch/first | 1.3082 | 1.1931 | 0.0066 | 0.0598 | 8 |
| cls-reg-meanpatch/max | 1.2740 | 1.1561 | 0.0070 | 0.0612 | 8 |
| reg/avg | 1.2673 | 1.1533 | 0.0070 | 0.0611 | 8 |
| reg/avgmax | 1.2733 | 1.1587 | 0.0065 | 0.0609 | 8 |
| reg/first | 1.1103 | 0.9945 | 0.0064 | 0.0602 | 8 |
| reg/max | 1.2681 | 1.1524 | 0.0065 | 0.0598 | 8 |
| patch-reg/avg | 1.3052 | 1.1923 | 0.0067 | 0.0597 | 8 |
| patch-reg/avgmax | 1.2770 | 1.1616 | 0.0069 | 0.0603 | 8 |
| patch-reg/first | 1.0949 | 0.9811 | 0.0065 | 0.0599 | 8 |
| patch-reg/max | 1.2612 | 1.1459 | 0.0067 | 0.0598 | 8 |

### Qualitative

- CLS-only pooling is slightly worse than auto/auto without bbox; the best no-bbox result uses `cls-meanpatch/avg`.
- With bbox, CLS variants are strong, but the best overall is `cls-reg-meanpatch/avgmax` (+0.38 pp over CLS).
- Register-only and patch-reg/first are the weakest; `reduce=first` effectively selects CLS and is not optimal for no-bbox GZGC.
- Bbox cropping delivers the largest lift in accuracy (+24.81 pp over auto/auto).
- ECE remains stable across all pooling choices.

### Run Configuration

| Setting | Value |
|---------|-------|
| Dataset | GiraffeZebraID (GZGC, train 0.8, val ratio of test 0.5) |
| Split protocol | Closed-set split; test split divided 0.5/0.5 into val/test (WildFusion evaluation protocol) |
| Split sizes | n_train=5422, n_val=1237, n_test=266 |
| Extractor | DINOv3-ViT-B/16 |
| Similarity | cosine |
| Calibration | isotonic |
| k | 1 |
| mu | 0.45 |
| Seed | 0 |
| Device | cuda |
| Num workers | 8 (timing metadata) |

## Analysis

Pooling choice matters for GZGC, but the strongest gains come from bbox cropping. Without bbox, CLS-only pooling underperforms auto/auto and the best result comes from adding mean-patch tokens with average reduction. With bbox, adding registers and mean-patch tokens yields the top accuracy, but the margin over plain CLS is small. Register-only and patch-reg-first configurations are consistently weak, indicating that registers are only helpful in combination with CLS and mean-patch tokens. Calibration remains nearly unchanged, suggesting improvements are representation-driven.

### Confounders

- Single seed and split; variance across splits is unknown.
- The test split is small (266 images), so small deltas may be noisy.
- Only k=1 and isotonic calibration were evaluated; pooling effects may interact with other settings.

## Artifacts

| Type | Location |
|------|----------|
| Results JSON (auto/auto, no bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json` |
| Results JSON (auto/auto, bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json` |
| Results JSON (best, cls-meanpatch/avg, no bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-cls-meanpatch-avg_tr0.8_val0.5_seed0.json` |
| Results JSON (best, cls-reg-meanpatch/avgmax, bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-cls-reg-meanpatch-avgmax_tr0.8_val0.5_seed0_bbox.json` |
| Results JSON (worst tie, reg/first, no bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-reg-first_tr0.8_val0.5_seed0.json` |
| Results JSON (worst tie, reg/first, bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-reg-first_tr0.8_val0.5_seed0_bbox.json` |
| Timing JSON (auto/auto, no bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_timing.json` |
| Timing JSON (auto/auto, bbox) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json` |
| Analysis notes | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/analysis-24950.md` |
| Analysis notes (rerun) | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/analysis-25110.md` |
| Training script | `users/evan/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/train.sbatch` |

## Next Steps

- [ ] Re-run `cls-meanpatch/avg` and `cls-reg-meanpatch/avgmax` with additional seeds to validate gains.
- [ ] Carry the best bbox pooling choice into fusion baselines and compare against auto/auto.
- [ ] Test whether bbox gains hold on another dataset with reliable boxes.

**Leads to**: fusion baselines
