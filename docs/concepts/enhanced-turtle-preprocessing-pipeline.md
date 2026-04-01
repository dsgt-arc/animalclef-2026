# Concept: Enhanced Preprocessing Pipeline for Sea Turtle 3D Reconstruction

**Status**: developing
**Created**: 2026-04-01
**Updated**: 2026-04-01

## Idea

A revised preprocessing pipeline for MagicPony 3D reconstruction that addresses the three root problems found in experiment 008 v1-v5: tiny images, water color variation, and poor silhouette signal. The pipeline applies five ordered stages:

1. **Super-resolution** (DRCT-L x4, multi-pass up to 3x) — upscale sub-256px images to 256px+ minimum
2. **Grayscale conversion** — removes water color cast entirely (teal, green, brown variations carry zero identity info for loggerheads)
3. **Histogram stretch** (percentile-based, 1st/99th) — normalizes brightness range from water-compressed ~80-180 to full 0-255
4. **Unsharp masking** (sigma=5, strength=1.5) — sharpens scute boundary edges
5. **Segmentation** (local variance win=31 + convex hull) — generates binary turtle/background mask without neural network
6. **MagicPony data prep** — resize to 256x256 WITHOUT black padding

## Motivation

Experiment 008 v1-v5 progression showed:

- v1: blob (no silhouette signal from tight crops)
- v3: good constrained shape but distorted projection (full ellipsoid)
- v4: too rigid dome
- v5: good poses (96-99% SAM overlap) but blocky shape from black padding creating rectangular silhouette

The new pipeline fixes the root causes:

- SR addresses tiny images (33.6% of train <128px, some as small as 11px)
- Grayscale + hist stretch + unsharp removes water variation and enhances scute contrast
- Local variance segmentation produces clean head-outline masks without padding artifacts
- No black padding means the SDF sees real head silhouettes

## Background

- Explored in experiment 008-sea-turtle-reid
- SR evaluation in experiment 009-super-resolution-reid (Phase 3 benchmarking in progress)
- Enhancement gallery comparisons at: `users/anthony/experiments/008-sea-turtle-reid/artifacts/exploration/color-normalization/`
- Related concept: [grayscale-preprocessing-underwater-reid](grayscale-preprocessing-underwater-reid.md)
- Related concept: [super-resolution-for-reid](super-resolution-for-reid.md)

Key findings from exploration:

- DRCT-L x4 is best SR choice (regression-based, lowest hallucination risk, SOTA PSNR)
- Multi-pass SR: 5364 images need 1 pass, 923 need 2, 8 need 3
- Gray + hist stretch + unsharp produces best scute contrast without artifacts (CLAHE has block artifacts)
- Local variance + convex hull (win=31, morph=11, blur=3) produces clean head masks comparable to SAM

## Open Questions

- Does the full pipeline produce better MagicPony shapes than v5?
- Does grayscale hurt the texture MLP (it only has luminance to learn)?
- Is local variance + convex hull sufficient as a mask, or does it need refinement via semi-supervised training?
- What are the optimal unsharp parameters across the resolution range?
- Should enhancement parameters adapt to image resolution?

## Testable Hypotheses

1. MagicPony trained on this pipeline will learn a recognizable turtle head shape (not blob, not box)
2. Mask loss will converge lower than v5 because masks match actual head outline
3. UV textures will show clearer scute patterns because grayscale removes water color noise
4. The pipeline is fully automated (no manual annotation needed)

## Connections

- **Based on**: experiment 008 v1-v5, experiment 009, grayscale-preprocessing-underwater-reid concept
- **Related to**: super-resolution-for-reid, canonical-representations-for-animal-reid, sam3-masking-animalclef
- **Could lead to**: experiment 008 v6 training run, semi-supervised segmentation refinement

## Notes

The pipeline ordering is intentional: SR must come first because downstream steps assume reasonable resolution. Grayscale before histogram stretch avoids per-channel normalization issues. Unsharp after histogram stretch operates on the full dynamic range. Segmentation is last because it benefits from all prior enhancement steps.
