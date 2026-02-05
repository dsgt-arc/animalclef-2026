# Global Baselines

Global-only k-NN baselines that mirror the WildFusion setup and sweep token pooling with bbox crops.

**Last Updated**: 2026-01-23

## Overall Summary

- Bbox cropping is the strongest lever on GZGC (+0.218 to +0.598 top-1), while WhaleSharkID sees a moderate gain only for MegaDescriptor-L.
- DINOv2 pooling on WhaleSharkID is effectively flat (<0.2 pp), while DINOv3 pooling yields a larger gain (+2.90 to +4.58 pp); DINOv2/3 pooling on GZGC yields modest gains (1.1-4.1 pp).
- ECE stays nearly constant across poolings (about 0.044 WhaleSharkID, about 0.048 GZGC), indicating accuracy changes stem from representation quality.
- Patch/first is consistently the worst pooling choice; best choices are patch/max or all/avgmax (DINOv2) and prefix/avgmax (DINOv3).
- MegaDescriptor-L on GZGC hits 0.9173 top-1 with bbox; dataset-specific paper baselines remain unverified.

## WildFusion Paper Verification

Source: Table 3 (Baseline Performance) in https://arxiv.org/pdf/2408.12934 (see also https://arxiv.org/html/2408.12934v1). Paper values below are MegaDescriptor-L-384 and WildFusion (all) top-1 accuracies; our comparisons are against the MegaDescriptor-L column because this README covers global-only baselines.

| Dataset | Paper MegaDescriptor-L-384 | Paper WildFusion (all) | Our MegaDescriptor-L (no bbox) | Delta vs paper | Our MegaDescriptor-L (bbox) | Delta vs paper |
|---------|---------------------------|------------------------|--------------------------------|----------------|-----------------------------|----------------|
| WhaleSharkID | 0.6204 | 0.8033 | 0.5435 | -0.0769 | 0.6458 | +0.0254 |
| GiraffeZebraID | 0.8298 | 0.9574 | 0.3195 | -0.5103 | 0.9173 | +0.0875 |

- Paper numbers are dataset-specific from Table 3; our runs follow the same closed-set split protocol but explicitly toggle bbox cropping, which the paper does not detail for WhaleSharkID/GiraffeZebraID.
- The large gap between no-bbox GZGC and the paper baseline suggests bbox cropping or preprocessing differences; bbox runs align more closely with the paper scale.
- Global-only baselines are expected to trail WildFusion (all) results because they lack local matching scores.

## Shared Setup

- Model eval: k-NN (k=1), cosine similarity, isotonic calibration, mu=0.45.
- Split protocol: train_ratio 0.8, val_ratio_of_test 0.5, seed 0 (closed-set retrieval).
- Datasets: WhaleSharkID (n_train=6108, n_val=930, n_test=655) and GiraffeZebraID (n_train=5422, n_val=1237, n_test=266).
- Bbox usage: dataset-provided boxes; some images lack boxes (see references).

## Token Definitions (DINOv2/DINOv3)

- `cls`: class token only.
- `reg`: register tokens only (requires DINOv2 reg4 or DINOv3).
- `cls-reg`/`prefix`: class + register tokens.
- `patch`: patch tokens only.
- `patch-reg`: register + patch tokens.
- `all`: cls + register + patch tokens.
- `cls-meanpatch`: cls + mean(patch).
- `cls-reg-meanpatch`/`prefix-meanpatch`: (cls + reg) + mean(patch).

## References

- `docs/references/literature/2026-01-02-wildfusion-calibrated-similarity-fusion.md`
- `docs/references/literature/2026-01-20-whale-shark-id-dataset.md`
- `docs/references/literature/2026-01-20-great-zebra-giraffe-id-dataset.md`

## Experiment Index

| ID | Dataset | Focus | Status | Results | Artifacts |
|----|---------|-------|--------|---------|-----------|
| `001-ws-megadescriptor-l` | WhaleSharkID | MegaDescriptor-L bbox sweep | complete | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/results.md` | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/` |
| `002-ws-dinov2-vitb14-pooling` | WhaleSharkID | DINOv2 pooling + bbox sweep | complete | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/results.md` | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/` |
| `003-ws-dinov3-vitb16-pooling` | WhaleSharkID | DINOv3 pooling + bbox sweep | complete | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/results.md` | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/` |
| `004-gzgc-megadescriptor-l` | GZGC | MegaDescriptor-L bbox sweep | complete | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/results.md` | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/` |
| `005-gzgc-dinov2-vitb14-pooling` | GZGC | DINOv2 pooling + bbox sweep | complete | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/results.md` | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/` |
| `006-gzgc-dinov3-vitb16-pooling` | GZGC | DINOv3 pooling + bbox sweep | complete | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/results.md` | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/` |

## Experiments

### 001-ws-megadescriptor-l (WhaleSharkID)

**Summary**: Bbox cropping improves top-1 by +10.23 pp; calibration slightly worsens.
**Status**: complete

#### Observations

##### Quantitative

| Metric | No bbox | Bbox | Delta |
|--------|---------|------|-------|
| Top-1 accuracy | 0.5435 | 0.6458 | +0.1023 |
| ECE | 0.0466 | 0.0478 | +0.0012 |

##### Qualitative

- Bbox crops deliver a sizable accuracy bump on the same split.
- ECE ticks upward, so calibration does not benefit from bbox in this run.
- Timing indicates fast evaluation (~1.48 s total for bbox) on n_train=6108, n_val=930, n_test=655.

#### Analysis

The WhaleSharkID dataset provides bounding boxes for each individual, and cropping appears to boost retrieval accuracy substantially without improving calibration. The lack of a published per-dataset MegaDescriptor-L baseline in the WildFusion reference keeps competitiveness unresolved.

#### Artifacts

- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/analysis-24929.md`

#### Next Steps

- [ ] Add the paper baseline numbers (or source citation) for WhaleSharkID to validate competitiveness.
- [ ] Repeat with another seed or split to confirm bbox stability.
- [ ] Verify the split protocol alignment with WildFusion for WhaleSharkID.

### 002-ws-dinov2-vitb14-pooling (WhaleSharkID)

**Summary**: Pooling choices barely move accuracy; bbox cropping has no effect, and patch/first is the clear failure case.
**Status**: complete

#### Observations

##### Quantitative

| Metric | No bbox | Bbox |
|--------|---------|------|
| Baseline (auto/auto) | 0.2427 | 0.2427 |
| Best pooling | 0.2443 (patch/max) | 0.2427 (auto/auto tie) |
| Worst pooling | 0.1786 (patch/first) | 0.1450 (patch/first) |
| ECE range | 0.043998-0.044010 | 0.043990-0.044005 |

##### Qualitative

- Pooling gains are far below the +1 pp success threshold.
- Bbox cropping does not change accuracy for the baseline or best pooling.
- Evaluation remains fast (~1.36 s total) on n_train=6108, n_val=930, n_test=655.

#### Analysis

DINOv2-ViT-B/14 appears insensitive to pooling choices on WhaleSharkID; the only strong signal is that patch/first is harmful. The flat bbox effect may stem from the dataset already being cleanly framed or the backbone not being re-id tuned.

#### Artifacts

- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-patch-max_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/002-ws-dinov2-vitb14-pooling/analysis-24946.md`

#### Next Steps

- [ ] Try a stronger backbone (DINOv2 ViT-L/14 or MegaDescriptor) and repeat pooling on WhaleSharkID.
- [ ] Add a second seed to confirm the flat pooling outcome.
- [ ] Inspect why patch/first collapses accuracy (token selection or aggregation issue).

### 003-ws-dinov3-vitb16-pooling (WhaleSharkID)

**Summary**: Prefix/first pooling is the strongest option; bbox improves the baseline but does not beat the best no-bbox run.
**Status**: complete

#### Observations

##### Quantitative

| Metric | No bbox | Bbox |
|--------|---------|------|
| Baseline (auto/auto) | 0.2183 | 0.2336 |
| Best pooling | 0.2641 (prefix/first) | 0.2626 (prefix/first) |
| Worst pooling | 0.2061 (patch-reg/first) | 0.2046 (patch-reg/first) |
| ECE range | 0.044002-0.044021 | 0.043999-0.044017 |

##### Qualitative

- Prefix/first is consistently best; reg/first and patch-reg/first collapse accuracy.
- Bbox raises the auto/auto baseline by +1.53 pp, but the best no-bbox run still edges the best bbox by ~0.15 pp.
- ECE stays flat across the sweep, so improvements are accuracy-driven.

#### Analysis

Pooling choice is a meaningful lever for WhaleSharkID on DINOv3-ViT-B/16, clearing the +1 pp threshold in both bbox modes. Bbox helps the baseline but does not improve the best configuration, suggesting prefix tokens capture enough context without cropping.

#### Artifacts

- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-prefix-first_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-prefix-first_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/003-ws-dinov3-vitb16-pooling/analysis-24947.md`

#### Next Steps

- [ ] Re-run prefix/first and prefix/avg with additional seeds to validate the gain.
- [ ] Carry prefix/first into fusion baselines and compare against auto/auto.
- [ ] Align worker counts before comparing evaluation timing.

### 004-gzgc-megadescriptor-l (GZGC)

**Summary**: Bbox cropping yields a massive top-1 jump (+59.77 pp) with only a minor ECE increase.
**Status**: complete

#### Observations

##### Quantitative

| Metric | No bbox | Bbox | Delta |
|--------|---------|------|-------|
| Top-1 accuracy | 0.3195 | 0.9173 | +0.5977 |
| ECE | 0.04816 | 0.04976 | +0.00160 |
| Total eval wall time (s) | 1.36 | 1.39 | +0.03 |

##### Qualitative

- Bbox cropping dominates performance outcomes on GZGC.
- Calibration remains essentially stable despite the accuracy jump.
- Split sizes are n_train=5422, n_val=1237, n_test=266.

#### Analysis

The GZGC dataset includes substantial background variation and partial detections; focusing on animal crops dramatically boosts MegaDescriptor-L retrieval. WildFusion references do not report a GZGC-specific baseline, so competitiveness is still unknown.

#### Artifacts

- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/analysis-24948.md`

#### Next Steps

- [ ] Locate or compute a GZGC MegaDescriptor-L baseline from the paper to compare.
- [ ] Run additional seeds to confirm the extremely large bbox effect.
- [ ] Check bbox coverage/quality to explain the low no-bbox baseline.

### 005-gzgc-dinov2-vitb14-pooling (GZGC)

**Summary**: Pooling matters on GZGC; patch/max or all/avgmax wins and bbox cropping adds a large boost.
**Status**: complete

#### Observations

##### Quantitative

| Metric | No bbox | Bbox |
|--------|---------|------|
| Baseline (auto/auto) | 0.2068 | 0.4248 |
| Best pooling | 0.2406 (patch/max or all/avgmax) | 0.4662 (patch/max or all/avgmax) |
| Worst pooling | 0.1805 (patch/first) | 0.2669 (patch/first) |
| ECE range | 0.048001-0.048089 | 0.047995-0.048079 |

##### Qualitative

- Pooling delivers a meaningful gain (+3.38 pp no-bbox, +4.14 pp bbox).
- Bbox cropping adds +0.2180 top-1 over auto/auto.
- Runtime is ~1.61 s total with calibration dominating; splits are n_train=5422, n_val=1237, n_test=266.

#### Analysis

Unlike WhaleSharkID, GZGC benefits from pooling choices, with patch/all tokens aggregated by max or avgmax outperforming auto pooling. Bbox crops again dominate, consistent with the dataset's varied backgrounds and partial annotations.

#### Artifacts

- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-patch-max_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tok-patch-max_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/ext-dinov2-vitb14_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_timing.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/analysis-24949.md`

#### Next Steps

- [ ] Re-run patch/max and all/avgmax with another seed to confirm stability.
- [ ] Carry the winning pooling choice into fusion baselines.
- [ ] Validate bbox gains on another dataset with reliable boxes.

### 006-gzgc-dinov3-vitb16-pooling (GZGC)

**Summary**: Prefix pooling (class + register tokens) is best; bbox crops add a large accuracy lift while ECE stays flat.
**Status**: complete

#### Observations

##### Quantitative

| Metric | No bbox | Bbox |
|--------|---------|------|
| Baseline (auto/auto) | 0.2368 | 0.4850 |
| Best pooling | 0.2481 (prefix/avgmax) | 0.5150 (prefix/avgmax or prefix/first) |
| Worst pooling | 0.2030 (patch-reg/first) | 0.3609 (patch-reg/first) |
| ECE range | 0.048010-0.048093 | 0.048044-0.048129 |

##### Qualitative

- Prefix pooling consistently leads; patch-reg/first is weakest.
- Bbox cropping adds +0.2481 top-1 for the baseline.
- Evaluation is fast (~1.28 s total) on n_train=5422, n_val=1237, n_test=266.

#### Analysis

Including register tokens via prefix pooling improves DINOv3 representations, likely capturing more global context than auto pooling. Bbox crops remain the dominant lever on GZGC, while calibration stays stable.

#### Artifacts

- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-prefix-avgmax_tr0.8_val0.5_seed0.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tok-prefix-avgmax_tr0.8_val0.5_seed0_bbox.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/artifacts/ext-dinov3-vitb16_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_timing.json`
- `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling/analysis-24950.md`

#### Next Steps

- [ ] Repeat prefix/avgmax and prefix/first with another seed.
- [ ] Use the best pooling in fusion baselines.
- [ ] Compare prefix pooling against a stronger DINOv3 backbone (if available).
