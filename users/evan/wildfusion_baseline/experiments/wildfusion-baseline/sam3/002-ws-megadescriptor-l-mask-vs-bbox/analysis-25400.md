[0m
[0m
> build · zai-org/GLM-4.7-Flash
I'll analyze the experiment directory to gather the relevant files and information.
[0m$ [0mfind /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox -name "*.md" -o -name "*.json" | head -20
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/proposal.md
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/results.md
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto_timing.json
/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/analysis-25390.md
[0m
[0m
total 11
drwxrws--- 3 esmit61 esmit61-g    6 Feb  4 21:47 .
drwxrws--- 5 esmit61 esmit61-g    4 Feb  4 13:46 ..
-rw-rw---- 1 esmit61 esmit61-g  129 Feb  4 20:39 analysis-25390.md
-rw-rw---- 1 esmit61 esmit61-g 1852 Feb  4 21:48 analysis-25400.md.tmp
drwxr-s--- 2 esmit61 esmit61-g    8 Feb  4 21:44 artifacts
-rw-rw---- 1 esmit61 esmit61-g 2246 Feb  4 18:51 proposal.md
-rw-rw---- 1 esmit61 esmit61-g 1320 Feb  4 18:51 results.md
-rw-rw---- 1 esmit61 esmit61-g 2592 Feb  4 21:44 train.sbatch
[0m$ [0mls -la /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/results.md
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/proposal.md
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/analysis-25390.md
[0m
[0m$ [0mls -lt /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/*.json | head -5
[0m-rw-rw---- 1 esmit61 esmit61-g  622 Feb  4 18:26 /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto.json
-rw-rw---- 1 esmit61 esmit61-g 1667 Feb  4 18:26 /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto_timing.json
-rw-rw---- 1 esmit61 esmit61-g  543 Feb  4 17:54 /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json
-rw-rw---- 1 esmit61 esmit61-g 1567 Feb  4 17:54 /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json

[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_mask-sam3-mask-auto_timing.json
# Analysis: SAM3 Masked vs BBox Crops (WhaleSharkID, MegaDescriptor-L-384)

## Summary

The hypothesis that SAM3-masked bbox crops would improve top-1 accuracy over bbox-only crops is **NOT supported**. SAM3 masking caused a significant accuracy drop (64.58% → 51.45%, -13.13 percentage points). The opposite of the proposed improvement was observed.

## Metrics

| Metric | BBox-only | BBox + SAM3 mask | Delta |
|--------|-----------|------------------|-------|
| Top-1 accuracy | 0.6458 (64.58%) | 0.5145 (51.45%) | -0.1313 (-13.13%) |
| ECE | 0.0478 | 0.0461 | -0.0017 (slight improvement) |
| Total eval wall time | 1.84s | 1.53s | -0.31s (-16.8%) |

## Observations

- **Major accuracy degradation**: SAM3 masks caused a ~13-point drop in top-1 accuracy, failing to recover signal lost in hard masking
- **ECE improved slightly**: Better calibration (0.0478 → 0.0461) 
- **Faster execution**: Evaluation 16.8% faster with masks
- **Qualitative analysis missing**: No visual inspection or qualitative assessment of mask quality
- **Runtime impact minimal**: Despite more complex masking, evaluation was actually faster

## Confounders

- **Mask quality likely poor**: SAM3 auto prompt masks may be segmenting incorrectly, capturing background noise or excluding critical whale features
- **Missing mask-crop variant**: Only mask mode (zeroing background) was tested, not mask-crop (preserving crop area) - prevents determining if the issue is background removal vs crop quality
- **Single seed**: No statistical significance testing or multiple seeds to verify robustness
- **No baseline comparison to mask quality**: Cannot determine if SAM3 masks on this dataset are fundamentally unsuitable

## Next Steps

- Investigate SAM3 mask quality directly: Spot-check sample images to identify masking failures
- Implement and test mask-crop variant to isolate background removal effects
- Consider alternative mask sources (SAM2, DINOv2, manual prompts) if SAM3 proves unsuitable
- Run multiple seeds with bbox-only baseline to establish statistical significance baseline
- Determine if accuracy drop correlates with specific failure modes (e.g., mask fragmentation, boundary issues)
