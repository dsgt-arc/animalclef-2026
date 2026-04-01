# 009 Super-Resolution for Re-ID — Results

**Generated**: 2026-03-31 20:05
**Updated**: 2026-03-31 (added analysis and conclusions)

## Overview

Two-track evaluation of DRCT-L x4 super-resolution as preprocessing:
- **Track A (SeaTurtleID2022)**: resolution recovery for sub-128px images
- **Track B (LynxID2025)**: quality enhancement for noisy camera trap images

**Setup**: 200 images per track, DRCT-L x4 via spandrel, MegaDescriptor-L-384
embeddings, evaluated on train split (test labels hidden).

### SeaTurtleID2022

- Total images: 9229 (train: 8729, test: 500)
- SR embeddings available: yes

#### Retrieval Metrics

| Variant | Rank-1 | Rank-5 |
|---------|--------|--------|
| Original | 0.879 | 0.905 |
| SR-enhanced | 0.879 | 0.906 |

Rank-1 delta: +0.000

#### Clustering (HDBSCAN on train split)

| Variant | ARI | Clusters | Noise |
|---------|-----|----------|-------|
| Original | 0.113 | 272 | 2058 |
| SR-enhanced | 0.113 | 271 | 2063 |

ARI delta: -0.000

#### Identity Confusion

- Queries where NN identity changed: 8/1658 (0.5%)
- Beneficial (wrong→correct): 2
- Harmful (correct→wrong): 0
- Net: +2 (+0.1%)

#### Per-Resolution-Bucket Retrieval (Rank-1)

| Bucket | N (query) | Original | SR | Delta |
|--------|-----------|----------|-----|-------|
| <64px | 165 | 0.430 | 0.436 | +0.006 |
| 64-128px | 371 | 0.849 | 0.852 | +0.003 |
| 128-256px | 632 | 0.968 | 0.968 | +0.000 |
| 256-512px | 393 | 0.977 | 0.977 | +0.000 |
| 512px+ | 97 | 0.773 | 0.773 | +0.000 |

### LynxID2025

- Total images: 3903 (train: 2957, test: 946)
- SR embeddings available: yes

#### Retrieval Metrics

| Variant | Rank-1 | Rank-5 |
|---------|--------|--------|
| Original | 0.543 | 0.755 |
| SR-enhanced | 0.543 | 0.755 |

Rank-1 delta: +0.000

#### Clustering (HDBSCAN on train split)

| Variant | ARI | Clusters | Noise |
|---------|-----|----------|-------|
| Original | 0.003 | 2 | 376 |
| SR-enhanced | 0.003 | 2 | 375 |

ARI delta: +0.000

#### Identity Confusion

- Queries where NN identity changed: 0/576 (0.0%)
- Beneficial (wrong→correct): 0
- Harmful (correct→wrong): 0

#### Per-Resolution-Bucket Retrieval (Rank-1)

| Bucket | N (query) | Original | SR | Delta |
|--------|-----------|----------|-----|-------|
| 128-256px | 6 | 0.333 | 0.333 | +0.000 |
| 256-512px | 49 | 0.490 | 0.490 | +0.000 |
| 512px+ | 521 | 0.551 | 0.551 | +0.000 |

## Analysis

### Track A (SeaTurtleID2022): No meaningful improvement

The sub-64px and 64-128px bucket deltas (+0.006, +0.003) correspond to ~1 extra
correct retrieval each — well within noise for these sample sizes. Only 8/1658
queries changed nearest-neighbor identity at all, meaning SR produced nearly
identical embeddings.

**Why**: Visual inspection of before/after shows that sub-64px turtle images are
genuinely unrecognizable blobs. DRCT x4 (53px → 212px) adds some structure but
cannot reconstruct meaningful scute patterns from so little information. The
feature extractor sees roughly the same signal either way.

**Evaluation caveat**: Only 200/2964 sub-128px images were SR'd, so most gallery
embeddings are unchanged. This severely dilutes any potential effect. A full-scale
run might show a slightly larger delta, but the per-image embedding similarity
suggests the ceiling is low.

### Track B (LynxID2025): Zero effect

Zero queries changed nearest-neighbor identity (0/576). SR and original
embeddings are functionally identical.

**Why**: The pipeline downscales 900-1200px lynx images to 1024px, then DRCT x4
upscales to ~4096px, then MegaDescriptor resizes to 384px. Both paths collapse to
the same 384px input. Visual inspection confirms SR *smoothed* the spot patterns
rather than sharpening them — DRCT is trained for upscaling degradation, not
camera trap IR noise/grain.

The bottleneck is MegaDescriptor's 384px input resolution, not source image
quality. For images already >384px, SR is a roundtrip that adds no information.

### Before/After Examples

**Turtle** (53x36 → 212x144): Original is a green-brown smear. SR adds slight
structure but not enough for identity discrimination.
- Original: `images/SeaTurtleID2022/train/t186/ZgkPCOEweu_2972.JPG`
- SR: `artifacts/sr-images/SeaTurtleID2022/ZgkPCOEweu_2972.png`

**Lynx** (595x595 → 2380x2380): Visually near-identical. SR slightly smoothed
the pelage texture rather than enhancing spots.
- Original: `images/LynxID2025/train/46/3cca976...b328b9e4.jpg`
- SR: `artifacts/sr-images/LynxID2025/3cca976...b328b9e4.png`

## Conclusions

**Standalone SR preprocessing does not meaningfully improve MegaDescriptor
embeddings for either species.** The experiment meets the rejection criteria for
both tracks.

### Why SR fails here

1. **DRCT is an upscaler, not a denoiser.** Trained on bicubic downsampling
   degradation, it doesn't address camera trap noise, IR grain, or motion blur.
2. **MegaDescriptor's 384px input is the bottleneck.** For lynx images already
   at 600-1200px, any SR enhancement is erased by the final resize.
3. **Sub-64px images are unsalvageable.** No SR model can reconstruct identity
   features from <4000 pixels of information.
4. **Two-stage SR+re-ID is inferior to joint training.** Literature confirms
   standalone SR optimizes for perceptual quality, not identity-discriminative
   features.

### What might actually help

- **Dedicated denoiser** (NAFNet, Restormer) for IR camera trap noise, applied
  before the backbone resize
- **Higher-resolution backbone** (DINOv2 at 518px, or patch-based local features
  at native resolution) to capture more fine-grained detail
- **Fine-tuning MegaDescriptor** on species-specific data
- **Local feature matching** (SuperPoint/LightGlue) which operates at native
  resolution and doesn't discard detail via global resize
- **Confidence weighting** for low-res images in clustering, rather than trying
  to enhance them
