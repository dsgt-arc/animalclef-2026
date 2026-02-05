# Results: Global Baseline (WhaleSharkID, DINOv2-ViT-B/14 Pooling Sweep)

**Date Completed**: 2026-01-22
**Author**: evan

## Summary

Reviewed all 13 token-pooling configs across 2 bbox modes (26 result JSONs + 26 timing JSONs). Accuracy is largely flat around 24.3%. The best no-bbox results (all/max and patch/max) reach 24.43%, only +0.15 pp over auto/auto, while bbox runs do not improve the baseline at all. Calibration is stable (ECE 0.043990 to 0.044010). Median total wall time is 1.3918 s without bbox (mixed 8/32 workers) and 1.5058 s with bbox (8 workers).

**Verdict**: rejected

## Observations

### Quantitative

**No bbox sweep (13 configs)**

| Config | Top-1 accuracy | ECE | Delta vs auto/auto |
|--------|----------------|-----|-------------------|
| auto/auto | 0.2427 (24.27%) | 0.044004 | +0.0000 (+0.00 pp) |
| all/avg | 0.2092 (20.92%) | 0.044001 | -0.0336 (-3.36 pp) |
| all/avgmax | 0.2366 (23.66%) | 0.044003 | -0.0061 (-0.61 pp) |
| all/first | 0.2427 (24.27%) | 0.044005 | +0.0000 (+0.00 pp) |
| all/max | 0.2443 (24.43%) | 0.044006 | +0.0015 (+0.15 pp) |
| cls/avg | 0.2427 (24.27%) | 0.044004 | +0.0000 (+0.00 pp) |
| cls/avgmax | 0.2427 (24.27%) | 0.044004 | +0.0000 (+0.00 pp) |
| cls/first | 0.2427 (24.27%) | 0.044004 | +0.0000 (+0.00 pp) |
| cls/max | 0.2427 (24.27%) | 0.044004 | +0.0000 (+0.00 pp) |
| patch/avg | 0.2107 (21.07%) | 0.044002 | -0.0321 (-3.21 pp) |
| patch/avgmax | 0.2336 (23.36%) | 0.044003 | -0.0092 (-0.92 pp) |
| patch/first | 0.1786 (17.86%) | 0.043998 | -0.0641 (-6.41 pp) |
| patch/max | 0.2443 (24.43%) | 0.044010 | +0.0015 (+0.15 pp) |

**BBox sweep (13 configs)**

| Config | Top-1 accuracy | ECE | Delta vs auto/auto |
|--------|----------------|-----|-------------------|
| auto/auto | 0.2427 (24.27%) | 0.044003 | +0.0000 (+0.00 pp) |
| all/avg | 0.2153 (21.53%) | 0.044005 | -0.0275 (-2.75 pp) |
| all/avgmax | 0.2107 (21.07%) | 0.044002 | -0.0321 (-3.21 pp) |
| all/first | 0.2427 (24.27%) | 0.044003 | +0.0000 (+0.00 pp) |
| all/max | 0.1908 (19.08%) | 0.044000 | -0.0519 (-5.19 pp) |
| cls/avg | 0.2427 (24.27%) | 0.044003 | +0.0000 (+0.00 pp) |
| cls/avgmax | 0.2427 (24.27%) | 0.044003 | +0.0000 (+0.00 pp) |
| cls/first | 0.2427 (24.27%) | 0.044003 | +0.0000 (+0.00 pp) |
| cls/max | 0.2427 (24.27%) | 0.044003 | +0.0000 (+0.00 pp) |
| patch/avg | 0.2153 (21.53%) | 0.044005 | -0.0275 (-2.75 pp) |
| patch/avgmax | 0.2107 (21.07%) | 0.044002 | -0.0321 (-3.21 pp) |
| patch/first | 0.1450 (14.50%) | 0.043990 | -0.0977 (-9.77 pp) |
| patch/max | 0.1924 (19.24%) | 0.044000 | -0.0504 (-5.04 pp) |

**ECE ranges**

| Mode | Min ECE | Max ECE |
|------|---------|---------|
| No bbox | 0.043998 | 0.044010 |
| Bbox | 0.043990 | 0.044005 |

### Timing

**Timing summary**

| Mode | Num workers | Total wall min (s) | Total wall median (s) | Total wall max (s) | Calibration median (s) | kNN median (s) | ECE median (s) |
|------|-------------|--------------------|-----------------------|--------------------|------------------------|----------------|----------------|
| No bbox | 8, 32 | 1.3299 | 1.3918 | 1.5187 | 1.1509 | 0.0144 | 0.1768 |
| Bbox | 8 | 1.3935 | 1.5058 | 1.5756 | 1.2336 | 0.0157 | 0.2000 |

**Timing details (no bbox, 13 configs)**

| Config | Total wall (s) | calib_fit_predict (s) | knn_predict (s) | ece (s) | Num workers |
|--------|----------------|-----------------------|-----------------|---------|-------------|
| auto/auto | 1.3598 | 1.1020 | 0.0166 | 0.1830 | 32 |
| all/avg | 1.3843 | 1.1486 | 0.0140 | 0.1657 | 8 |
| all/avgmax | 1.3823 | 1.1295 | 0.0144 | 0.1811 | 8 |
| all/first | 1.4593 | 1.1931 | 0.0156 | 0.1854 | 8 |
| all/max | 1.4673 | 1.1905 | 0.0157 | 0.1996 | 8 |
| cls/avg | 1.4326 | 1.1759 | 0.0241 | 0.1738 | 32 |
| cls/avgmax | 1.3764 | 1.1289 | 0.0126 | 0.1741 | 32 |
| cls/first | 1.3918 | 1.1509 | 0.0124 | 0.1695 | 32 |
| cls/max | 1.4254 | 1.1702 | 0.0132 | 0.1835 | 32 |
| patch/avg | 1.4749 | 1.2118 | 0.0174 | 0.1845 | 32 |
| patch/avgmax | 1.3397 | 1.0928 | 0.0146 | 0.1712 | 8 |
| patch/first | 1.5187 | 1.2668 | 0.0128 | 0.1768 | 8 |
| patch/max | 1.3299 | 1.0800 | 0.0135 | 0.1763 | 32 |

**Timing details (bbox, 13 configs)**

| Config | Total wall (s) | calib_fit_predict (s) | knn_predict (s) | ece (s) | Num workers |
|--------|----------------|-----------------------|-----------------|---------|-------------|
| auto/auto | 1.5483 | 1.2656 | 0.0160 | 0.2000 | 8 |
| all/avg | 1.5019 | 1.2395 | 0.0152 | 0.1857 | 8 |
| all/avgmax | 1.4646 | 1.1868 | 0.0149 | 0.2034 | 8 |
| all/first | 1.5248 | 1.2474 | 0.0162 | 0.1992 | 8 |
| all/max | 1.3935 | 1.1205 | 0.0156 | 0.1824 | 8 |
| cls/avg | 1.5178 | 1.2355 | 0.0160 | 0.2016 | 8 |
| cls/avgmax | 1.4656 | 1.1855 | 0.0130 | 0.2008 | 8 |
| cls/first | 1.5617 | 1.2665 | 0.0160 | 0.2089 | 8 |
| cls/max | 1.5053 | 1.2158 | 0.0157 | 0.2041 | 8 |
| patch/avg | 1.5140 | 1.2336 | 0.0210 | 0.1985 | 8 |
| patch/avgmax | 1.5058 | 1.2336 | 0.0157 | 0.1889 | 8 |
| patch/first | 1.5756 | 1.2979 | 0.0146 | 0.2038 | 8 |
| patch/max | 1.4134 | 1.1433 | 0.0145 | 0.1898 | 8 |

### Qualitative

- Pooling choice barely changes accuracy; gains are within +0.15 pp of baseline.
- Bbox does not improve DINOv2-ViT-B/14 accuracy for this sweep; the auto/auto baseline is identical with and without bbox.
- Patch/first collapses accuracy in both modes and should be avoided.
- Calibration is effectively unchanged across configurations.

### Run Configuration

| Setting | Value |
|---------|-------|
| Dataset | WhaleSharkID (train 0.8, val ratio of test 0.5) |
| Split protocol | Closed-set split; test split divided 0.5/0.5 into val/test (WildFusion evaluation protocol) |
| Split sizes | n_train=6108, n_val=930, n_test=655 |
| Extractor | DINOv2-ViT-B/14 |
| Similarity | cosine |
| Calibration | isotonic |
| k | 1 |
| mu | 0.45 |
| Seed | 0 |
| Device | cuda |
| Num workers | 8-32 (timing metadata) |

## Analysis

The pooling sweep does not produce a meaningful accuracy improvement over the auto/auto baseline, so the hypothesis is rejected. The best no-bbox results (all/max and patch/max) yield only a +0.15 pp gain, far below the +1 pp success criterion, and bbox runs show no improvement. Calibration remains stable across configurations, indicating pooling choice is not materially changing score distributions for this backbone. Patch/first is a clear failure case and should be avoided.

### Confounders

- Single seed and split; variance across splits is unknown.
- Timing metadata mixes worker counts (8 vs 32) between configs, so runtime comparisons are not strictly controlled.
- DINOv2 is not re-id tuned, so the low absolute accuracy may be expected regardless of pooling.

## Artifacts

| Type | Location |
|------|----------|
| Results JSON (auto/auto, no bbox) | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json` |
| Results JSON (auto/auto, bbox) | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json` |
| Results JSON (best tie, all/max) | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-all-max_tr0.8_val0.5_seed0.json` |
| Results JSON (best tie, patch/max) | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-patch-max_tr0.8_val0.5_seed0.json` |
| Results JSON (worst, patch/first bbox) | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-patch-first_tr0.8_val0.5_seed0_bbox.json` |
| Timing JSON (auto/auto, no bbox) | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_timing.json` |
| Timing JSON (auto/auto, bbox) | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json` |
| Training script | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/train.sbatch` |
| Analysis notes | `users/evan/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/analysis-24946.md` |

## Next Steps

- [ ] Try a larger DINOv2 backbone (ViT-L/14) or a re-id tuned global model to see if pooling matters when the base accuracy is higher.
- [ ] Re-run a second seed or split to confirm the flat pooling behavior.
- [ ] Investigate why patch/first collapses accuracy (confirm that token selection is intended).

**Leads to**: fusion baselines
