# Proposal: Super-Resolution Preprocessing for Wildlife Re-ID

**Status**: in-progress
**Created**: 2026-03-31
**Author**: anthony

## Hypothesis

Regression-based super-resolution (DRCT) applied as a preprocessing step will
improve re-ID embedding quality for two species with distinct degradation
profiles:

1. **SeaTurtleID2022 — resolution recovery**: 33.6% of train and 6.4% of test
   images have shorter side <128px. SR upscaling should produce more informative
   embeddings than bicubic interpolation for these tiny crops.

2. **LynxID2025 — quality enhancement**: images are large (median 895-1153px)
   but camera trap conditions introduce IR grain, low contrast, and motion blur
   that wash out the spot patterns used for identification. SR as a
   denoising/sharpening step should improve spot visibility even at adequate
   resolutions.

## Background

Feature extractors (DINOv2 at 518px, MegaDescriptor at 384px) resize all
inputs to a fixed size. Two distinct problems arise:

**Resolution problem (turtles)**: A 48px turtle head crop upscaled 8x via
bicubic to 384px is blurry noise — the embedding carries little identity info.
SR models learn texture priors that can reconstruct plausible scute patterns
from limited pixel data.

**Quality problem (lynx)**: A 900px nighttime IR image has adequate resolution
but degraded signal — grain, low dynamic range, motion blur. The spot patterns
that distinguish individual lynx become hard to resolve. SR models trained on
real-world degradations can denoise and sharpen these textures, potentially
improving the feature extractor's ability to pick up identity-discriminative
spots.

These are fundamentally **two different SR modes**:
- **Mode A — Upscale**: small images → larger, more detailed (turtles)
- **Mode B — Enhance**: adequate-resolution but degraded images → cleaner texture (lynx)

The hallucination risk differs: Mode A has lower risk (recovering structure from
limited data) while Mode B has higher risk (sharpening could fabricate spot
patterns that don't exist). Evaluation must track identity confusion separately
for each mode.

See `docs/concepts/super-resolution-for-reid.md` for full literature review.

## Phase 1 Results: Resolution Profiling

Completed 2026-03-31. See `artifacts/resolution-profile/summary.md`.

| Dataset | Test <128px | Test <256px | Median | Range |
|---------|-------------|-------------|--------|-------|
| **SeaTurtleID2022** | **32 (6.4%)** | **132 (26.4%)** | 412px | 74-2144px |
| LynxID2025 | 0 (0%) | 6 (0.6%) | 1153px | 151-4949px |
| SalamanderID2025 | 0 (0%) | 2 (0.3%) | 1035px | 242-2033px |
| TexasHornedLizards | 0 (0%) | 1 (0.4%) | 1428px | 212-3024px |

**Key finding**: Only SeaTurtleID2022 has a meaningful fraction of low-res
images. But lynx images, while large, suffer from quality degradation (IR
noise, low contrast) that pure resolution numbers don't capture.

## Method

### Two-track approach

#### Track A: SeaTurtleID2022 — Resolution Recovery

- **Target**: images with shorter side <128px (train: 2,932 / test: 32)
- **SR mode**: DRCT x2 upscaling on sub-128px images only
- **Rationale**: these images are too small for MegaDescriptor (384px input) to
  extract meaningful features via bicubic resize alone
- **Expected outcome**: improved embeddings for the long tail of tiny crops

#### Track B: LynxID2025 — Quality Enhancement

- **Target**: all lynx images (or night/IR subset if orientation metadata allows filtering)
- **SR mode**: DRCT x2 applied as denoising/sharpening, even on large images
  (downscale to working resolution first if needed to fit VRAM)
- **Rationale**: camera trap IR images have grain and low contrast that obscure
  the spot patterns biologists use for identification
- **Expected outcome**: sharper spot patterns → better feature discrimination
- **Higher hallucination risk**: must carefully track identity confusion rate

### Setup

| Component | Details |
|-----------|---------|
| Data | SeaTurtleID2022 + LynxID2025 |
| Compute | 1x GPU (RTX 6000), ~6-8 GB VRAM for DRCT |
| Dependencies | spandrel, torch, timm, wildlife-tools, DRCT pretrained weights |
| Code | `scripts/` in this experiment |

### Procedure

1. ~~**Resolution profiling**~~ *(completed — see Phase 1 Results above)*
2. **SR preprocessing — Track A (turtle)**: apply DRCT x2 to turtle images with
   shorter side <128px. Optionally extend to <256px if initial results are positive.
3. **SR preprocessing — Track B (lynx)**: apply DRCT x2 to all lynx images as
   quality enhancement. Compare against applying only to night/degraded images.
4. **Embedding extraction**: run MegaDescriptor-L-384 on original and
   SR-enhanced image sets for both species
5. **Evaluation**: compare Rank-1/5 retrieval and ARI per species, per track
6. **Ablation**: DRCT vs bicubic, x2 vs x4, threshold sensitivity (Track A),
   all-images vs night-only (Track B)

### Variables

- **Independent**: SR method (none / bicubic / DRCT x2), application strategy
  (threshold-based for turtles, all-images for lynx)
- **Dependent**: ARI, Rank-1, Rank-5, per-bucket accuracy, identity confusion rate
- **Controlled**: feature extractor (MegaDescriptor-L-384), clustering method

## Evaluation

### Metrics

| Metric | Description | Applies to |
|--------|-------------|------------|
| ARI | Adjusted Rand Index — competition metric | Both tracks |
| Rank-1 / Rank-5 | Retrieval accuracy for known identities | Both tracks |
| Per-bucket ARI | ARI for images in each resolution bucket | Track A |
| Identity confusion rate | How often SR flips nearest-neighbor identity | Both tracks (critical for Track B) |
| Spot visibility score | Manual inspection of spot sharpness before/after | Track B |

### Baseline

- No SR preprocessing (bicubic resize to backbone input size)
- Current best ARI from experiment 004 (WildFusion): 0.206

### Success Criteria

**Track A (turtle — resolution recovery)**:
- **Confirm if**: sub-128px bucket Rank-1 improves by >5%, or overall turtle ARI improves by >0.01
- **Reject if**: overall turtle ARI degrades or identity confusion rate >10%

**Track B (lynx — quality enhancement)**:
- **Confirm if**: overall lynx ARI improves by >0.01, with identity confusion rate <5%
- **Reject if**: identity confusion rate >10% (hallucinated spots causing false matches)

## Risks and Open Questions

1. **Hallucination risk is higher for Track B**: SR applied to adequate-resolution
   images has more room to fabricate texture detail. Identity confusion rate is
   the critical safety metric.
2. **Night/IR domain gap**: DRCT is trained on natural RGB images. IR camera trap
   images are a different domain — SR may not generalize well. May need to
   evaluate Real-DRCT-GAN variant (trained on real-world degradations) despite
   higher hallucination risk.
3. **VRAM for large lynx images**: applying DRCT x2 to a 1200px image produces a
   2400px output — may need tiled inference or downscale-then-SR strategy.
4. **No night/day metadata**: LynxID2025 metadata has orientation but no
   lighting condition. May need to classify IR vs daylight images by histogram
   analysis or train a simple classifier.
5. **Compute budget**: Track B processes ~3,900 lynx images at full resolution,
   significantly more expensive than Track A's ~3,000 tiny turtle crops.

## Limitations

- SR models trained on natural images may not generalize to underwater turtle
  photos or IR camera trap images
- Regression SR is faithful but won't recover detail that truly isn't there
  (<64px turtle images may be unsalvageable)
- Does not explore joint SR+re-ID training (future work if standalone SR shows promise)
- Track B effectiveness depends on whether DRCT actually improves spot visibility
  on IR images — this is unproven and the main experimental question
