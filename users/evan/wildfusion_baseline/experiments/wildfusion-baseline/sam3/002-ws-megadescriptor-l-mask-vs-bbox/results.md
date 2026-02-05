# Results: SAM3 Masked vs BBox Crops (WhaleSharkID, MegaDescriptor-L-384)

**Date Completed**: 2026-02-04
**Author**: evan

## Summary

SAM3 masking degrades top-1 accuracy vs bbox-only crops. Mask-crop recovers some accuracy but still trails bbox-only by 1.37 pp. ECE improves slightly for both mask variants, and evaluation is faster than bbox-only.

**Verdict**: does not support hypothesis

## Observations

### Quantitative

| Metric | BBox-only | BBox + SAM3 mask | Delta (mask - bbox) | BBox + SAM3 mask-crop | Delta (mask-crop - bbox) |
|--------|-----------|------------------|---------------------|------------------------|---------------------------|
| Top-1 accuracy | 0.6458 (64.58%) | 0.5145 (51.45%) | -0.1313 (-13.13 pp) | 0.6321 (63.21%) | -0.0137 (-1.37 pp) |
| ECE | 0.0478 | 0.0461 | -0.0017 | 0.0475 | -0.0003 |
| Total eval wall time (s) | 1.8424 | 1.5295 | -0.3129 | 1.7327 | -0.1097 |

### Qualitative

- SAM3 masks hurt retrieval accuracy substantially; mask-crop recovers most but still underperforms bbox-only.
- Calibration improves slightly for both mask variants.
- Masked variants run faster than bbox-only in evaluation.

## Analysis

The SAM3 mask variant sharply reduces accuracy relative to bbox-only, while mask-crop closes most of the gap but still fails to surpass bbox-only. Given identical splits and extractor settings, the hypothesis that SAM3 masking improves top-1 accuracy is not supported for WhaleSharkID with MegaDescriptor-L-384.

### Confounders

- Single split/seed; variance across splits is unknown.
- Mask quality was not inspected; auto prompt may mis-segment.
- Only SAM3 auto prompt tested; no alternative mask sources.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/` |
| Results JSON (bbox) | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json` |
| Results JSON (bbox + mask) | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto.json` |
| Results JSON (bbox + mask-crop) | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-crop-auto.json` |
| Timing JSON (bbox) | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json` |
| Timing JSON (bbox + mask) | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto_timing.json` |
| Timing JSON (bbox + mask-crop) | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-crop-auto_timing.json` |
| Analysis notes | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/analysis-25405.md` |
| Training script | `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/train.sbatch` |
| Job ID | 25405 |

## Next Steps

- [ ] Spot-check masked crops for obvious failures.
- [ ] Try alternative mask prompts or sources to test sensitivity.
- [ ] Run additional seeds to confirm the observed deltas.
