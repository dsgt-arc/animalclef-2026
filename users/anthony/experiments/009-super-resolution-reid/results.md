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

---

## Phase 3: Degradation-Aware SR Benchmark

**Job**: 6130123 — 1h05m, COMPLETED
**Generated**: 2026-04-01

Benchmarked DRCT-L x4 on 200 stratified high-res turtle images (>256px shorter
side, 40 per orientation) with 6 degradation types at 3 target sizes.

### Results

| Target | Degradation | PSNR(degraded) | PSNR(SR) | Gain | SSIM(SR) | Passes |
|--------|-------------|---------------|----------|------|----------|--------|
| **32px** | bicubic | 25.43 | 26.50 | **+1.07** | 0.658 | 2.0 |
| | blur | 25.28 | 26.38 | **+1.10** | 0.649 | 2.0 |
| | blur+jpeg | 23.09 | 22.89 | -0.21 | 0.527 | 2.0 |
| | jpeg q50 | 23.13 | 22.88 | -0.26 | 0.527 | 2.0 |
| | jpeg q20 | 22.04 | 21.67 | -0.37 | 0.490 | 2.0 |
| | noise | 19.78 | 16.83 | **-2.95** | 0.246 | 2.0 |
| **64px** | bicubic | 28.68 | 29.85 | **+1.17** | 0.797 | 1.1 |
| | blur | 27.83 | 28.66 | **+0.83** | 0.751 | 1.1 |
| | blur+jpeg | 25.41 | 25.23 | -0.18 | 0.605 | 1.1 |
| | jpeg q50 | 25.62 | 25.29 | -0.33 | 0.614 | 1.1 |
| | jpeg q20 | 24.27 | 23.79 | -0.48 | 0.553 | 1.1 |
| | noise | 20.51 | 17.09 | **-3.42** | 0.201 | 1.1 |
| **128px** | bicubic | 33.33 | 34.83 | **+1.50** | 0.928 | 1.0 |
| | blur | 29.40 | 29.65 | **+0.25** | 0.802 | 1.0 |
| | blur+jpeg | 27.54 | 27.41 | -0.12 | 0.701 | 1.0 |
| | jpeg q50 | 28.68 | 28.21 | -0.47 | 0.750 | 1.0 |
| | jpeg q20 | 26.78 | 26.20 | -0.58 | 0.667 | 1.0 |
| | noise | 21.03 | 17.31 | **-3.72** | 0.201 | 1.0 |

### Analysis

**DRCT helps only on bicubic degradation** (its training distribution):
+1.1 to +1.5 dB PSNR gain. This is expected — the model learned to invert
bicubic downsampling.

**DRCT hurts on JPEG degradation**: -0.2 to -0.6 dB. The model amplifies
JPEG block artifacts and ringing instead of removing them. Worse at higher
quality (q50 vs q20) because the artifacts are more structured.

**DRCT severely hurts on noise**: -3.0 to -3.7 dB. The model treats noise
as signal and amplifies it through the upscaling network.

**Blur is borderline**: Small positive gain (+0.25 to +1.1 dB). DRCT can
partially deconvolve Gaussian blur, but this wasn't in its training set so
gains are modest.

### Implications

The real low-res turtle images are almost certainly **JPEG-compressed crops**
(the dataset is .JPG files), not clean bicubic downsamples. This means DRCT
is likely amplifying JPEG artifacts on the actual data, not recovering detail.

**Recommendation**: Before SR, apply a JPEG artifact removal / denoising step
(NAFNet, Restormer, or FBCNN which is specifically designed for JPEG). Or use
an SR model trained on realistic degradations (Real-ESRGAN degradation pipeline
but with a regression loss instead of GAN loss to avoid hallucination).

### Artifacts

- Per-image results: `artifacts/benchmark/results.csv`
- Aggregated summary: `artifacts/benchmark/summary.csv`
- Visual comparison: `artifacts/benchmark/sample_grid.png`
