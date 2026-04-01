# Concept: Grayscale Preprocessing for Underwater Turtle Re-ID

**Status**: developing
**Created**: 2026-04-01
**Updated**: 2026-04-01

## Idea

Convert underwater sea turtle images to grayscale and apply histogram stretch +
unsharp masking as a preprocessing step before SAM segmentation and 3D
reconstruction. This removes the dominant source of cross-image variation
(water color/turbidity) while preserving and enhancing the identity-discriminative
signal (scute boundary patterns).

The proposed pipeline order:
```
Raw image → SR (if <256px) → Grayscale → Histogram stretch → Unsharp mask → SAM → MagicPony
```

## Motivation

SeaTurtleID2022 images exhibit extreme variation in water conditions:
- **Color cast**: ranging from deep teal to murky brown depending on depth,
  turbidity, and lighting angle
- **Low contrast**: water scatters light uniformly, compressing the useful
  brightness range into a narrow band (e.g., 80-180 out of 0-255)
- **Inconsistent illumination**: surface reflections, caustics, and depth-dependent
  red absorption create uneven lighting across the frame

These effects are purely environmental — they carry zero identity information.
But they dominate the pixel values, meaning any model (SAM segmentation,
MagicPony texture MLP, MegaDescriptor embeddings) wastes capacity modeling
water variation instead of scute patterns.

Loggerhead turtle identity is encoded in the **geometric pattern of scute
boundaries** — the pentagon/hexagon shapes on the carapace and head scales.
These patterns are visible in grayscale as brightness edges between adjacent
scutes. Color adds no identity information for loggerheads (they're all
olive/brown).

## Background

### Enhancement methods evaluated

Six grayscale enhancement methods were compared on SR'd turtle images
(see `008-sea-turtle-reid/artifacts/exploration/color-normalization/`):

| Method | Scute contrast | Artifacts | Consistency | Notes |
|--------|---------------|-----------|-------------|-------|
| Plain grayscale | Low | None | High | Compressed dynamic range |
| Histogram stretch | Good | None | High | Full 0-255 range, percentile-based |
| Unsharp masking | Edge-sharp | None | High | Boosts local edges, doesn't fix range |
| **Hist stretch + unsharp** | **Best** | **None** | **High** | **Full range + sharp edges** |
| Multi-scale Retinex | Dramatic | None | Medium | Sometimes over-enhances, inconsistent |
| Homomorphic filtering | Variable | None | Low | Washed out on some images |
| CLAHE | High | **Blocky tiles** | High | 8x8 grid creates visible artifacts |

**Hist stretch + unsharp** emerged as the best combination:
- Histogram stretch normalizes the global brightness range (fixes water-compressed contrast)
- Unsharp masking amplifies local edge contrast (sharpens scute boundaries)
- No tiling artifacts (unlike CLAHE)
- Consistent results across diverse water conditions

### How histogram stretch works

Maps the 1st percentile pixel value to 0 and 99th percentile to 255, linearly
stretching everything in between. The percentile clipping prevents outlier
pixels (specular highlights, dead black spots) from compressing the useful
range.

### How unsharp masking works

```
sharpened = original + strength × (original - gaussian_blur(original))
```

Subtracts a blurred copy to isolate high-frequency detail (edges), then adds
that detail back with amplification. Where two scute plates meet, the small
brightness difference gets boosted into a strong visible boundary.

### Why grayscale before SAM

Current pipeline runs SAM on raw color images, then SR separately. For tiny
images (11-256px), SAM gets a blurry, color-dominated input and produces
imperfect masks. Running SR + grayscale enhancement first gives SAM:
- Higher resolution input (post-SR)
- Clearer foreground/background contrast (post-enhancement)
- No distracting color variation

### Prior art

- Sea-thru (Akkaynak & Treibitz, 2019): Physics-based underwater color
  correction via depth-dependent absorption modeling. More principled but
  requires depth estimation.
- Underwater image enhancement literature generally targets perceptual
  quality, not downstream task performance (re-ID, segmentation).

## Open Questions

- Does grayscale preprocessing improve SAM mask quality on small turtle images?
- Does removing color hurt re-ID for any edge cases (e.g., turtles with
  distinctive coloring like barnacle stains or algae patches)?
- What are the optimal histogram stretch percentiles (1/99 vs 2/98 vs 5/95)?
- What unsharp sigma and strength work best across the resolution range?
- Should enhancement parameters adapt to resolution (stronger for tiny SR'd
  images, lighter for high-res originals)?
- Does this preprocessing help MagicPony's texture MLP learn better UV maps?

## Testable Hypotheses

1. **SAM mask quality improves**: SAM masks on grayscale-enhanced SR images
   will have higher IoU with manually annotated turtle boundaries than SAM
   masks on raw color images (especially for sub-128px originals).

2. **MagicPony texture learning improves**: Training MagicPony on
   grayscale-enhanced inputs will produce less noisy UV textures and lower
   RGB loss at convergence, because the model doesn't need to learn water
   color variation.

3. **Re-ID embedding quality improves**: MegaDescriptor embeddings on
   grayscale-enhanced images will show higher same-identity cosine similarity
   and lower different-identity similarity than embeddings on raw color images.

4. **No identity information is lost**: Grayscale conversion does not reduce
   Rank-1 retrieval accuracy for loggerhead turtles (color is not
   identity-discriminative for this species).

## Connections

- **Based on**: [super-resolution-for-reid](super-resolution-for-reid.md),
  experiment 008 (sea turtle MagicPony), experiment 009 (SR benchmarking)
- **Related to**: [canonical-representations-for-animal-reid](canonical-representations-for-animal-reid.md),
  [sam3-masking-animalclef](sam3-masking-animalclef.md)
- **Could lead to**: Revised 008 pipeline (SR → enhance → SAM → MagicPony),
  species-specific preprocessing strategies for other AnimalCLEF datasets

## Notes

- This approach is specific to loggerheads — lynx spot patterns may benefit
  from color information, and salamander markings are inherently color-based.
  Per-species preprocessing strategies may be needed.
- The enhancement gallery is at:
  `users/anthony/experiments/008-sea-turtle-reid/artifacts/exploration/color-normalization/`
- Parameters used in exploration: CLAHE clipLimit=3.0/tileGridSize=8x8,
  unsharp sigma=5/strength=1.5, retinex sigmas=(15,80,250),
  hist stretch percentiles=(1,99).
