[0m
> build · zai-org/GLM-4.7-Flash
[0m
I'll analyze the experiment directory by first exploring its structure and then reading the key files.
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/proposal.md
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/results.md
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto_timing.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-crop-auto.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-crop-auto_timing.json
[0m$ [0mfind /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox -type f -name "*.md" -o -name "*.json" | head -20[0m

[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/proposal.md
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/results.md
[0m[0m


[0m$ [0mls -lt /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/*.json | head -1-rw-rw---- 1 esmit61 esmit61-g  627 Feb  4 22:55 /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-crop-auto.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-crop-auto.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto.json
# Analysis: SAM3 Masked vs BBox Crops (WhaleSharkID, MegaDescriptor-L-384)

## Summary
SAM3 masking degrades top-1 accuracy vs bbox-only crops. Mask-crop recovers some accuracy but still trails bbox-only by 1.37 pp. The hypothesis is **not supported**.

## Metrics
| Metric | BBox-only | BBox + SAM3 mask | Delta (mask - bbox) | BBox + SAM3 mask-crop | Delta (mask-crop - bbox) |
|--------|-----------|------------------|---------------------|------------------------|---------------------------|
| Top-1 accuracy | 64.58% | 51.45% | -13.13 pp | 63.21% | -1.37 pp |
| ECE | 0.0478 | 0.0461 | -0.0017 | 0.0475 | -0.0003 |
| Total eval wall time (s) | 1.8424 | 1.5295 | -0.3129 | 1.7327 | -0.1097 |

## Observations
- SAM3 masks hurt retrieval accuracy substantially; mask-crop recovers most but still underperforms bbox-only
- Calibration improves slightly for both mask variants
- Masked variants run faster than bbox-only in evaluation

## Confounders
- Single split/seed; variance across splits is unknown
- Mask quality was not inspected; auto prompt may mis-segment
- Only SAM3 auto prompt tested; no alternative mask sources

## Next Steps
- Spot-check masked crops for obvious failures
- Try alternative mask prompts or sources to test sensitivity
- Run additional seeds to confirm the observed deltas
