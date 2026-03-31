# Proposal: Super-Resolution Preprocessing for Wildlife Re-ID

**Status**: proposed
**Created**: 2026-03-31
**Author**: anthony

## Hypothesis

Applying regression-based super-resolution (DRCT) to low-resolution animal
images before feature extraction will improve re-ID embedding quality and
ARI clustering accuracy, particularly for SeaTurtleID2022 where image sizes
range from 16px to 2000px. The improvement will be concentrated in the
sub-128px resolution bucket without degrading results for higher-res images.

## Background

Feature extractors (DINOv2 at 518px, MegaDescriptor at 384px) resize all
inputs to a fixed size. For very small images (e.g. 48px), bicubic upscaling
to 384px produces blurry, featureless inputs — the embeddings carry little
identity information.

Super-resolution models can reconstruct plausible texture detail from low-res
inputs, but GAN-based SR (Real-ESRGAN) and diffusion-based SR (GuideSR)
hallucinate details that could create false identity matches. Regression-based
SR (DRCT, HAT) is more faithful and safer for re-ID.

See `docs/concepts/super-resolution-for-reid.md` for full literature review.

## Method

### Approach

1. Profile resolution distributions across all four AnimalCLEF datasets
2. Apply conditional DRCT x2 super-resolution to images below a threshold
3. Extract embeddings with and without SR preprocessing
4. Compare per-bucket retrieval accuracy and overall ARI

### Setup

| Component | Details |
|-----------|---------|
| Data | All four AnimalCLEF 2026 datasets (LynxID, Salamander, SeaTurtle, HornedLizard) |
| Compute | 1x GPU (RTX 6000), ~6-8 GB VRAM for DRCT |
| Dependencies | spandrel, torch, DRCT pretrained weights (x2 and x4) |
| Code | `scripts/` in this experiment |

### Procedure

1. **Resolution profiling**: compute resolution histograms (shorter side) for
   all datasets, identify fraction of images below 64px, 128px, 256px
2. **SR preprocessing**: apply DRCT x2 to images with shorter side < 128px,
   save upscaled versions alongside originals
3. **Embedding extraction**: run DINOv2-L/14 and MegaDescriptor-L-384 on both
   original and SR-enhanced image sets
4. **Evaluation**: compare Rank-1/5 retrieval and ARI per dataset, broken down
   by resolution bucket
5. **Ablation**: compare DRCT vs bicubic upscaling, x2 vs x4, threshold
   sensitivity (64/96/128/192px)

### Variables

- **Independent**: SR method (none / bicubic / DRCT x2 / DRCT x4), threshold
- **Dependent**: ARI, Rank-1, Rank-5, per-bucket accuracy
- **Controlled**: feature extractor (DINOv2, MegaDescriptor), clustering method

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | Adjusted Rand Index — competition metric |
| Rank-1 / Rank-5 | Retrieval accuracy for known identities |
| Per-bucket ARI | ARI computed only for images in each resolution bucket |
| Identity confusion rate | How often SR images match the wrong identity vs. originals |

### Baseline

- No SR preprocessing (bicubic resize to backbone input size)
- Current best ARI from experiment 004 (WildFusion): 0.206

### Success Criteria

- **Confirm if**: SR improves overall ARI by >0.01 or sub-128px bucket ARI by >0.05
- **Reject if**: SR degrades overall ARI or increases identity confusion rate

## Limitations

- SR models are trained on natural images; may underperform on underwater
  turtle photos or IR camera trap images
- Regression SR is faithful but won't recover detail that truly isn't there
  (<64px images may be unsalvageable)
- Compute cost may not be justified if very few images are sub-128px
- Does not explore joint SR+re-ID training (future work if standalone SR shows promise)
