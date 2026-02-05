# Results: Global Baseline (WhaleSharkID, DINOv3-ViT-B/16 Pooling Sweep)

**Date Completed**: 2026-01-22
**Author**: evan

## Summary

Reviewed all 25 token-pooling configs across 2 bbox modes (50 result JSONs + 50 timing JSONs). CLS-only pooling is consistently best: 26.41% without bbox (+4.58 pp vs auto/auto) and 26.26% with bbox (+2.90 pp). Bbox raises the auto/auto baseline by +1.53 pp, but the best no-bbox run still edges the best bbox by 0.15 pp. Calibration is flat (ECE 0.043999 to 0.044021) and timing is steady around 1.33 s total wall per eval.

**Verdict**: accepted

## Observations

### Quantitative

**No bbox sweep (25 configs)**

| Config | Top-1 accuracy | ECE | Delta vs auto/auto |
|--------|----------------|-----|-------------------|
| auto/auto | 0.2183 (21.83%) | 0.044006 | +0.0000 (+0.00 pp) |
| cls/avg | 0.2641 (26.41%) | 0.044017 | +0.0458 (+4.58 pp) |
| cls/avgmax | 0.2641 (26.41%) | 0.044017 | +0.0458 (+4.58 pp) |
| cls/first | 0.2641 (26.41%) | 0.044017 | +0.0458 (+4.58 pp) |
| cls/max | 0.2641 (26.41%) | 0.044017 | +0.0458 (+4.58 pp) |
| cls-meanpatch/avg | 0.2580 (25.80%) | 0.044015 | +0.0397 (+3.97 pp) |
| cls-meanpatch/avgmax | 0.2534 (25.34%) | 0.044011 | +0.0351 (+3.51 pp) |
| cls-meanpatch/first | 0.2641 (26.41%) | 0.044017 | +0.0458 (+4.58 pp) |
| cls-meanpatch/max | 0.2626 (26.26%) | 0.044012 | +0.0443 (+4.43 pp) |
| cls-reg/avg | 0.2611 (26.11%) | 0.044021 | +0.0427 (+4.27 pp) |
| cls-reg/avgmax | 0.2550 (25.50%) | 0.044017 | +0.0366 (+3.66 pp) |
| cls-reg/first | 0.2641 (26.41%) | 0.044017 | +0.0458 (+4.58 pp) |
| cls-reg/max | 0.2534 (25.34%) | 0.044012 | +0.0351 (+3.51 pp) |
| cls-reg-meanpatch/avg | 0.2504 (25.04%) | 0.044015 | +0.0321 (+3.21 pp) |
| cls-reg-meanpatch/avgmax | 0.2550 (25.50%) | 0.044016 | +0.0366 (+3.66 pp) |
| cls-reg-meanpatch/first | 0.2641 (26.41%) | 0.044017 | +0.0458 (+4.58 pp) |
| cls-reg-meanpatch/max | 0.2580 (25.80%) | 0.044012 | +0.0397 (+3.97 pp) |
| reg/avg | 0.2427 (24.27%) | 0.044014 | +0.0244 (+2.44 pp) |
| reg/avgmax | 0.2351 (23.51%) | 0.044016 | +0.0168 (+1.68 pp) |
| reg/first | 0.2061 (20.61%) | 0.044002 | -0.0122 (-1.22 pp) |
| reg/max | 0.2351 (23.51%) | 0.044013 | +0.0168 (+1.68 pp) |
| patch-reg/avg | 0.2183 (21.83%) | 0.044005 | +0.0000 (+0.00 pp) |
| patch-reg/avgmax | 0.2275 (22.75%) | 0.044007 | +0.0092 (+0.92 pp) |
| patch-reg/first | 0.2061 (20.61%) | 0.044002 | -0.0122 (-1.22 pp) |
| patch-reg/max | 0.2382 (23.82%) | 0.044011 | +0.0198 (+1.98 pp) |

**BBox sweep (25 configs)**

| Config | Top-1 accuracy | ECE | Delta vs auto/auto |
|--------|----------------|-----|-------------------|
| auto/auto | 0.2336 (23.36%) | 0.044004 | +0.0000 (+0.00 pp) |
| cls/avg | 0.2626 (26.26%) | 0.044017 | +0.0290 (+2.90 pp) |
| cls/avgmax | 0.2626 (26.26%) | 0.044017 | +0.0290 (+2.90 pp) |
| cls/first | 0.2626 (26.26%) | 0.044017 | +0.0290 (+2.90 pp) |
| cls/max | 0.2626 (26.26%) | 0.044017 | +0.0290 (+2.90 pp) |
| cls-meanpatch/avg | 0.2458 (24.58%) | 0.044011 | +0.0122 (+1.22 pp) |
| cls-meanpatch/avgmax | 0.2519 (25.19%) | 0.044016 | +0.0183 (+1.83 pp) |
| cls-meanpatch/first | 0.2626 (26.26%) | 0.044017 | +0.0290 (+2.90 pp) |
| cls-meanpatch/max | 0.2550 (25.50%) | 0.044012 | +0.0214 (+2.14 pp) |
| cls-reg/avg | 0.2580 (25.80%) | 0.044013 | +0.0244 (+2.44 pp) |
| cls-reg/avgmax | 0.2565 (25.65%) | 0.044016 | +0.0229 (+2.29 pp) |
| cls-reg/first | 0.2626 (26.26%) | 0.044017 | +0.0290 (+2.90 pp) |
| cls-reg/max | 0.2550 (25.50%) | 0.044014 | +0.0214 (+2.14 pp) |
| cls-reg-meanpatch/avg | 0.2489 (24.89%) | 0.044009 | +0.0153 (+1.53 pp) |
| cls-reg-meanpatch/avgmax | 0.2534 (25.34%) | 0.044014 | +0.0198 (+1.98 pp) |
| cls-reg-meanpatch/first | 0.2626 (26.26%) | 0.044017 | +0.0290 (+2.90 pp) |
| cls-reg-meanpatch/max | 0.2534 (25.34%) | 0.044011 | +0.0198 (+1.98 pp) |
| reg/avg | 0.2580 (25.80%) | 0.044014 | +0.0244 (+2.44 pp) |
| reg/avgmax | 0.2382 (23.82%) | 0.044006 | +0.0046 (+0.46 pp) |
| reg/first | 0.2046 (20.46%) | 0.043999 | -0.0290 (-2.90 pp) |
| reg/max | 0.2366 (23.66%) | 0.044008 | +0.0031 (+0.31 pp) |
| patch-reg/avg | 0.2336 (23.36%) | 0.044005 | +0.0000 (+0.00 pp) |
| patch-reg/avgmax | 0.2183 (21.83%) | 0.044005 | -0.0153 (-1.53 pp) |
| patch-reg/first | 0.2046 (20.46%) | 0.043999 | -0.0290 (-2.90 pp) |
| patch-reg/max | 0.2244 (22.44%) | 0.044007 | -0.0092 (-0.92 pp) |

**ECE ranges**

| Mode | Min ECE | Max ECE |
|------|---------|---------|
| No bbox | 0.044002 | 0.044021 |
| Bbox | 0.043999 | 0.044017 |

### Timing

**Timing summary**

| Mode | Num workers | Total wall min (s) | Total wall median (s) | Total wall max (s) | Calibration median (s) | kNN median (s) | ECE median (s) |
|------|-------------|--------------------|-----------------------|--------------------|------------------------|----------------|----------------|
| No bbox | 8 | 1.1549 | 1.3339 | 1.3845 | 1.1058 | 0.0132 | 0.1695 |
| Bbox | 8 | 1.0736 | 1.3351 | 1.3561 | 1.1042 | 0.0134 | 0.1693 |

**Timing details (no bbox, 25 configs)**

| Config | Total wall (s) | calib_fit_predict (s) | knn_predict (s) | ece (s) | Num workers |
|--------|----------------|-----------------------|-----------------|---------|-------------|
| auto/auto | 1.3725 | 1.1460 | 0.0143 | 0.1637 | 8 |
| cls/avg | 1.3128 | 1.0971 | 0.0134 | 0.1557 | 8 |
| cls/avgmax | 1.3285 | 1.1058 | 0.0133 | 0.1636 | 8 |
| cls/first | 1.3248 | 1.1048 | 0.0131 | 0.1569 | 8 |
| cls/max | 1.3459 | 1.1166 | 0.0134 | 0.1694 | 8 |
| cls-meanpatch/avg | 1.3339 | 1.1045 | 0.0125 | 0.1681 | 8 |
| cls-meanpatch/avgmax | 1.3623 | 1.1320 | 0.0134 | 0.1695 | 8 |
| cls-meanpatch/first | 1.3433 | 1.1229 | 0.0130 | 0.1581 | 8 |
| cls-meanpatch/max | 1.3454 | 1.1142 | 0.0126 | 0.1720 | 8 |
| cls-reg/avg | 1.3278 | 1.1087 | 0.0131 | 0.1593 | 8 |
| cls-reg/avgmax | 1.3339 | 1.1036 | 0.0125 | 0.1700 | 8 |
| cls-reg/first | 1.3416 | 1.1111 | 0.0132 | 0.1682 | 8 |
| cls-reg/max | 1.3292 | 1.0976 | 0.0125 | 0.1701 | 8 |
| cls-reg-meanpatch/avg | 1.3549 | 1.1242 | 0.0130 | 0.1709 | 8 |
| cls-reg-meanpatch/avgmax | 1.3586 | 1.1197 | 0.0135 | 0.1777 | 8 |
| cls-reg-meanpatch/first | 1.3663 | 1.1347 | 0.0126 | 0.1707 | 8 |
| cls-reg-meanpatch/max | 1.2934 | 1.0766 | 0.0133 | 0.1563 | 8 |
| reg/avg | 1.3231 | 1.0884 | 0.0133 | 0.1721 | 8 |
| reg/avgmax | 1.3302 | 1.0956 | 0.0134 | 0.1720 | 8 |
| reg/first | 1.1549 | 0.9380 | 0.0127 | 0.1584 | 8 |
| reg/max | 1.3407 | 1.1072 | 0.0127 | 0.1717 | 8 |
| patch-reg/avg | 1.3845 | 1.1531 | 0.0133 | 0.1691 | 8 |
| patch-reg/avgmax | 1.3334 | 1.1024 | 0.0136 | 0.1699 | 8 |
| patch-reg/first | 1.1882 | 0.9559 | 0.0128 | 0.1715 | 8 |
| patch-reg/max | 1.3241 | 1.0857 | 0.0138 | 0.1740 | 8 |

**Timing details (bbox, 25 configs)**

| Config | Total wall (s) | calib_fit_predict (s) | knn_predict (s) | ece (s) | Num workers |
|--------|----------------|-----------------------|-----------------|---------|-------------|
| auto/auto | 1.3534 | 1.1221 | 0.0136 | 0.1705 | 8 |
| cls/avg | 1.3393 | 1.1066 | 0.0132 | 0.1706 | 8 |
| cls/avgmax | 1.3561 | 1.1241 | 0.0134 | 0.1709 | 8 |
| cls/first | 1.3382 | 1.1086 | 0.0131 | 0.1697 | 8 |
| cls/max | 1.3307 | 1.1008 | 0.0130 | 0.1693 | 8 |
| cls-meanpatch/avg | 1.3382 | 1.1170 | 0.0134 | 0.1595 | 8 |
| cls-meanpatch/avgmax | 1.3452 | 1.1125 | 0.0134 | 0.1723 | 8 |
| cls-meanpatch/first | 1.3310 | 1.0983 | 0.0133 | 0.1700 | 8 |
| cls-meanpatch/max | 1.3493 | 1.1168 | 0.0135 | 0.1723 | 8 |
| cls-reg/avg | 1.3361 | 1.1073 | 0.0133 | 0.1674 | 8 |
| cls-reg/avgmax | 1.3400 | 1.1086 | 0.0132 | 0.1709 | 8 |
| cls-reg/first | 1.3230 | 1.0921 | 0.0136 | 0.1686 | 8 |
| cls-reg/max | 1.3264 | 1.0922 | 0.0134 | 0.1716 | 8 |
| cls-reg-meanpatch/avg | 1.3195 | 1.0989 | 0.0136 | 0.1594 | 8 |
| cls-reg-meanpatch/avgmax | 1.3459 | 1.1112 | 0.0132 | 0.1726 | 8 |
| cls-reg-meanpatch/first | 1.3189 | 1.0941 | 0.0127 | 0.1641 | 8 |
| cls-reg-meanpatch/max | 1.2998 | 1.0762 | 0.0136 | 0.1615 | 8 |
| reg/avg | 1.3351 | 1.1042 | 0.0133 | 0.1684 | 8 |
| reg/avgmax | 1.3241 | 1.0954 | 0.0131 | 0.1686 | 8 |
| reg/first | 1.1125 | 0.8828 | 0.0131 | 0.1693 | 8 |
| reg/max | 1.3446 | 1.1145 | 0.0136 | 0.1692 | 8 |
| patch-reg/avg | 1.3443 | 1.1129 | 0.0134 | 0.1685 | 8 |
| patch-reg/avgmax | 1.2996 | 1.0722 | 0.0126 | 0.1670 | 8 |
| patch-reg/first | 1.0736 | 0.8556 | 0.0134 | 0.1579 | 8 |
| patch-reg/max | 1.2830 | 1.0520 | 0.0134 | 0.1695 | 8 |

### Qualitative

- CLS token pooling (token_source=cls) consistently delivers the best accuracy; reduce choice does not matter because only one token is present.
- CLS+meanpatch and CLS+register variants only match the best when reduce=first (effectively selecting CLS); averaging the extra tokens is slightly worse.
- Register-only and patch-reg variants underperform; reg/first and patch-reg/first are the worst configurations.
- Bbox improves the auto/auto baseline but does not beat the best no-bbox configuration.

### Run Configuration

| Setting | Value |
|---------|-------|
| Dataset | WhaleSharkID (train 0.8, val ratio of test 0.5) |
| Split protocol | Closed-set split; test split divided 0.5/0.5 into val/test (WildFusion evaluation protocol) |
| Split sizes | n_train=6108, n_val=930, n_test=655 |
| Extractor | DINOv3-ViT-B/16 |
| Similarity | cosine |
| Calibration | isotonic |
| k | 1 |
| mu | 0.45 |
| Seed | 0 |
| Device | cuda |
| Num workers | 8 (timing metadata) |

## Analysis

Pooling choice is a meaningful lever for DINOv3-ViT-B/16, but the gains are entirely driven by the CLS token. CLS-only pooling reaches 26.41% without bbox and 26.26% with bbox, comfortably clearing the +1 pp success criterion. Adding mean-patch or register tokens does not improve upon CLS; the only ties occur when reduce=first selects the CLS token. Registers alone and patch-reg combinations are consistently weaker, indicating register tokens are not a useful standalone representation for this backbone in this setup. Calibration remains stable across the sweep, so changes are accuracy-driven rather than calibration-driven.

### Confounders

- Single split/seed; variance across splits is unknown.
- Only k=1 and isotonic calibration were tested; pooling effects may differ with other settings.
- Timing reflects evaluation only and is not a full end-to-end training cost.

## Artifacts

| Type | Location |
|------|----------|
| Results JSON (auto/auto, no bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json` |
| Results JSON (auto/auto, bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json` |
| Results JSON (best tie, cls/avg, no bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-cls-avg_tr0.8_val0.5_seed0.json` |
| Results JSON (best tie, cls/avg, bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-cls-avg_tr0.8_val0.5_seed0_bbox.json` |
| Results JSON (worst tie, reg/first, no bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-reg-first_tr0.8_val0.5_seed0.json` |
| Results JSON (worst tie, reg/first, bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-reg-first_tr0.8_val0.5_seed0_bbox.json` |
| Timing JSON (auto/auto, no bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_timing.json` |
| Timing JSON (auto/auto, bbox) | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json` |
| Analysis notes | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/analysis-25109.md` |
| Training script | `users/evan/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/train.sbatch` |

## Next Steps

- [ ] Re-run CLS pooling (token_source=cls) with additional seeds to validate the gain.
- [ ] Carry CLS pooling into fusion baselines and compare against auto/auto.
- [ ] Align other hyperparameters (k, calibration) to test interaction effects.

**Leads to**: fusion baselines
