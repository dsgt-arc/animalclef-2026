# Concept: Super-Resolution as Preprocessing for Wildlife Re-ID

**Status**: exploring
**Created**: 2026-03-31
**Updated**: 2026-03-31 (v2: updated SOTA, added tooling)

## Idea

Use image super-resolution (SR) to upscale low-resolution animal images
*before* feature extraction, improving embedding quality for re-ID matching
and clustering. The key question: does SR recover real identity-discriminative
detail, or does it hallucinate plausible-but-wrong textures that hurt re-ID?

```
Low-res image (e.g. 48px) → SR model (x2/x4) → 224-384px input → DINOv2/MegaDescriptor → embedding
```

## Motivation

### The resolution problem in AnimalCLEF 2026

- **SeaTurtleID2022** images range from 16px to 2000px on their shorter side.
  The smallest crops are essentially unrecognizable even to humans.
- **LynxID2025** camera trap images can have distant/blurry captures.
- Feature extractors (DINOv2 at 518px, MegaDescriptor at 384px) must resize
  all inputs to a fixed size. A 48px image upscaled 8x via bicubic is just
  blurry noise at 384px.

### Why SR might help

- SR models learn texture priors from large datasets and can plausibly
  reconstruct fine detail that bicubic interpolation cannot.
- Literature shows +11% Rank-1 improvement in cross-resolution person re-ID
  (S3-CLIP, 2025) when resolution mismatch between query and gallery is severe.
- Even modest improvements on the low-res tail could shift ARI if those images
  are currently mis-clustered.

### Why SR might hurt

- GAN-based SR (Real-ESRGAN) **hallucinates texture details** — spot patterns,
  scale edges, skin markings that look real but are fabricated.
- For re-ID, a hallucinated spot pattern could create a false match or destroy
  a true one. This is fundamentally different from perceptual quality tasks.
- SR optimizes for PSNR/SSIM (perceptual quality), not identity preservation.
  Joint SR+re-ID training outperforms standalone SR preprocessing in the
  literature, but is much more complex to set up.

## Key Findings from Literature

### SR helps most in cross-resolution scenarios

When gallery images are high-res but queries are low-res (or vice versa), SR
reduces the domain gap. This matches our scenario: some turtle images are tiny
crops while others are large, high-quality photos.

### Regression-based SR > GAN-based SR for re-ID

| SR Type | Examples | Sharpness | Faithfulness | Re-ID Risk |
|---------|----------|-----------|--------------|------------|
| Regression (L1/L2) | SwinIR, HAT | Lower | Higher | Lower |
| GAN-based | Real-ESRGAN, ESRGAN | Higher | Lower | **Higher** |

GAN-based models produce crispy outputs but are more likely to fabricate
identity-altering details. For re-ID, faithfulness matters more than sharpness.

### Resolution thresholds

- **Below ~56-64px**: Even SR struggles to recover meaningful identity info.
  These images may be unsalvageable regardless of method.
- **64-150px**: SR sweet spot. Enough real information for SR to amplify,
  but bicubic upscaling to 224-384px produces poor embeddings.
- **Above ~150px**: Bicubic/Lanczos resizing to backbone input size is
  probably sufficient. SR adds cost and hallucination risk with marginal gain.

### Current SOTA (as of early 2026)

SwinIR (2021) has been surpassed. Current benchmark leaders on Urban100 x4:

| Model | Year | Urban100 x4 (dB) | vs SwinIR | Params | Type |
|-------|------|-------------------|-----------|--------|------|
| SwinIR | 2021 | 27.45 | baseline | ~12M | Regression |
| DAT | 2023 | ~27.9 | +0.45 | ~12M | Regression |
| HAT | 2023 | 27.97 | +0.52 | ~20M | Regression |
| **DRCT** | **2024** | **28.06** | **+0.61** | **~14M** | **Regression** |
| MambaIRv2 | 2025 | competitive | — | — | State-space |

**NTIRE 2025 winners** built on HAT + MambaIRv2. DRCT beats HAT-L with 33%
fewer parameters — best quality-per-param ratio.

**Lightweight tier**: SPAN variants (~0.13M params, ~25 fps) dominate the
efficient SR space (top-3 NTIRE 2025 Efficient SR).

**Diffusion-based SR** (GuideSR, TSD-SR) excels at perceptual quality but
achieves ~24 dB vs ~33 dB for regression models — maximum hallucination risk,
**worst choice for re-ID**.

### Practical model comparison

| Model | Speed | Quality (PSNR) | VRAM | Hallucination Risk | Re-ID Suitability |
|-------|-------|----------------|------|--------------------|-------------------|
| SPAN | Fastest (~25 fps) | Good | 2-3 GB | Medium | OK for speed |
| Real-ESRGAN | Fast | Good | 2-4 GB | **Higher** (GAN) | Avoid |
| SwinIR-S | Medium | High | 6-8 GB | Lower | Good (but outdated) |
| **DRCT** | Medium | **Highest** | 6-8 GB | **Lower** | **Best choice** |
| HAT | Slower | Very High | 12+ GB | Lower | Good |
| Diffusion (GuideSR) | Slow | Perceptual best | 8+ GB | **Highest** | **Avoid** |

**Recommendation**: DRCT is the best fit — highest fidelity, regression-based
(low hallucination), fewer params than HAT, good pretrained weights available.

### Tooling and availability

Both DRCT and HAT are available via **spandrel** (`uv add spandrel`), which
auto-detects architecture from `.pth` weight files — no need to clone repos
or install BasicSR.

```bash
# Install
uv add spandrel torch

# Download weights (DRCT x4 or HAT x4) from:
# - DRCT: https://github.com/ming053l/DRCT (Google Drive links)
# - HAT: HuggingFace `Acly/hat` or https://github.com/XPixelGroup/HAT
# - DRCT on HF: `aaronespasa/drct-super-resolution`
```

```python
from spandrel import ModelLoader
import torch

model = ModelLoader().load_from_file("weights/DRCT_SRx4.pth")
model.cuda().eval()
with torch.no_grad():
    output = model(input_tensor)  # BCHW float32, [0,1]
```

**Note**: spandrel does not provide tiling — for large images or limited VRAM,
tiled inference must be implemented manually (split input into overlapping
patches, SR each, stitch).

## Proposed Approach

### Conditional SR — only upscale what needs it

1. **Compute resolution histogram** for each dataset (shorter side in px).
2. **Set threshold**: only apply SR to images with shorter side < 128px.
3. **Use x2 upscaling** (not x4) to minimize hallucination.
4. **Use DRCT** (regression-based, current SOTA) over GAN-based or diffusion.
5. **A/B test**: compare ARI with and without SR preprocessing on a
   validation split.

### Evaluation plan

- Split each dataset by resolution bucket: <64px, 64-128px, 128-256px, 256px+.
- Extract embeddings (DINOv2/MegaDescriptor) with and without SR.
- Measure per-bucket retrieval accuracy (Rank-1, Rank-5) and overall ARI.
- Check for identity confusion: do SR-processed images match the *wrong*
  identity more often?

### Alternative: resolution-aware embedding weighting

Instead of (or in addition to) SR, weight low-res image embeddings with lower
confidence in the clustering step. This avoids hallucination risk entirely:

```
confidence = sigmoid((shorter_side - 64) / 32)  # low for tiny images
```

## Risks and Open Questions

1. **Hallucination vs. identity**: How do we verify SR isn't fabricating
   discriminative features? Need per-image identity preservation metrics.
2. **Compute budget**: Is the GPU time for SR justified by ARI improvement,
   given the small fraction of very-low-res images?
3. **Joint training**: Literature shows joint SR+re-ID > standalone SR, but
   this requires modifying the training pipeline significantly. Worth it?
4. **Dataset-specific tuning**: SR models trained on natural images may not
   generalize well to underwater turtle photos or IR camera trap images.

## Key References

- S3-CLIP (2025): Video SR + CLIP-ReID for cross-resolution person re-ID (+11% Rank-1)
- Jointly Adaptive Cross-Resolution ReID (2025): Joint SR+ReID outperforms two-stage
- Hallucination Score (2025): Metric for quantifying SR hallucinations
- Task-Driven Perceptual Loss (2024): SR optimized for downstream tasks differs from quality-optimized SR
- DRCT (CVPRW 2024): Current regression SOTA, dense residual transformer
- HAT (CVPR 2023 / TPAMI): Hybrid attention transformer, dominant competition backbone
- NTIRE 2025 SR Challenge: HAT + MambaIRv2 winners, SPAN efficient SR winners
- GuideSR (2025): Best one-step diffusion SR (avoid for re-ID — max hallucination)
- MegaDescriptor (WildlifeDatasets): 384px input, Swin-L backbone, wildlife-specific embeddings
- spandrel: Unified model loader for SR architectures (pip-installable, supports HAT + DRCT)

## Next Steps

- [ ] Generate resolution histograms for all four AnimalCLEF datasets
- [ ] Identify how many images fall below the 128px threshold
- [ ] `uv add spandrel` and download DRCT x4 weights
- [ ] If >5% of test images are sub-128px, run a quick DRCT experiment
- [ ] Compare ARI impact of SR vs. confidence-weighted embeddings
