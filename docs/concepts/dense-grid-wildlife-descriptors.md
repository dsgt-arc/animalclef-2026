# Concept: Dense Grid Wildlife Descriptors via Foundation Models

**Status**: nascent
**Created**: 2026-03-04
**Updated**: 2026-03-04

## Idea

Replace learned keypoint detectors (SuperPoint, ALIKED, SIFT) with a dense
grid of points masked by SAM 3 segmentation, using DINOv3 patch tokens as
descriptors. This produces keypoints that respond to biological patterns
(spots, scales, reticulations) rather than high-gradient corners and edges,
which is what rigid-scene detectors are optimized for.

The pipeline:

1. **SAM 3** segments the animal (optionally multi-class: body, spots, limbs)
2. **Dense grid** (e.g., stride 8px) is overlaid; points outside the mask are
   discarded — these become the "keypoints"
3. **DINOv3** extracts a dense feature map; patch tokens are sampled at grid
   coordinates to produce high-dimensional descriptors
4. **Matching** via LightGlue (custom head) or direct mutual nearest neighbors
   with spatial consistency filtering

This is essentially training data for a wildlife-domain keypoint detector:
the grid + mask defines *where* features should be detected, and DINOv3
defines *what* each feature looks like. A model like SuperPoint could then be
distilled from this to run efficiently at inference time.

## Motivation

Experiment 005 (keypoint visualization) confirms that SuperPoint/ALIKED/SIFT
fire on edges and high-contrast boundaries, not on the soft biological
patterns that distinguish individuals. The detectors are doing exactly what
they were trained to do — detect corners on buildings and rigid objects — and
no amount of hyperparameter tuning will fix the domain mismatch.

The core motivation is: **how do you get training signal for a wildlife
keypoint detector when you have no ground-truth correspondences?** The answer
is to use foundation model features as pseudo-ground-truth descriptors on a
deterministic grid, then distill a fast detector/descriptor network from that.

## Background

### Why sparse detectors fail on animals

- Trained on MegaDepth/ScanNet (rigid urban scenes)
- Detect gradient extrema → fire on fur/background boundaries, not on spots
- No semantic awareness: can't distinguish identical-looking spots on different
  body parts → severe spatial aliasing
- LightGlue's spatial consensus helps but can't recover from fundamentally
  wrong detections

### Foundation model features as descriptors

- DINOv2/v3 patch tokens encode rich semantic + spatial information
- Already proven for dense matching (RoMa, UFM use frozen DINO backbones)
- MegaDescriptor (Swin-L, ArcFace) may be even better for wildlife-specific
  discrimination — worth comparing against DINOv3

### Related work

- **RoMa v2**: frozen DINOv3 → dense warp (no keypoints at all)
- **Sem-MASt3R**: DINOv2 semantic similarity + NCNet spatial consensus
- **CKPE**: categorical keypoint embeddings that encode anatomical identity
- [Dense matching deep research](../references/deep-research/2026-03-04-dense-matching-canonicalization.md)

## Open Questions

- **LightGlue custom head vs direct matching**: Training a LightGlue head
  requires correspondence supervision. Mutual nearest neighbors + RANSAC may
  be sufficient and avoids the training loop entirely.
- **DINOv3 vs MegaDescriptor as backbone**: MegaDescriptor is trained on
  wildlife biometrics (ArcFace) so may separate individuals better, but DINOv3
  has stronger spatial/geometric priors.
- **Grid stride**: 8px matches DINOv3 patch size but may be too dense for
  LightGlue (thousands of points). Could subsample by descriptor diversity.
- **Distillation target**: Can a lightweight CNN (SuperPoint-sized) learn to
  reproduce the grid+mask detections and approximate DINOv3 descriptors?
- **SAM 3 mask granularity**: Full-body mask vs multi-class (spots, limbs,
  head) — finer masks give anatomical priors but add complexity.

## Testable Hypotheses

1. **Dense grid + DINOv3 descriptors produce more correct matches on wildlife
   than SuperPoint/ALIKED**: Measure by correspondence accuracy on image pairs
   with known identity (same individual, different pose).

2. **Masking to animal body eliminates >50% of false matches**: Compare match
   inlier ratio with and without SAM 3 mask filtering.

3. **MegaDescriptor descriptors at grid points outperform DINOv3 for
   individual discrimination**: Measure by retrieval accuracy (mAP) on
   WildlifeReID-10k or AnimalCLEF train set.

4. **A distilled SuperPoint-sized network can approximate the dense grid
   pipeline at 10× speed with <5% accuracy loss**: Train student on
   teacher's grid detections + descriptor embeddings.

## Connections

- **Evolves from**: [local-feature-matching-for-wildlife](local-feature-matching-for-wildlife.md) (using off-the-shelf detectors)
- **Related to**: [canonical-representations-for-animal-reid](canonical-representations-for-animal-reid.md), [sam3-masking-animalclef](sam3-masking-animalclef.md)
- **Informed by**: [dense-matching-canonicalization reference](../references/deep-research/2026-03-04-dense-matching-canonicalization.md)
- **Could lead to**: experiment proposal for dense grid extraction + matching evaluation on AnimalCLEF species
- **Informs**: 004-wildfusion-pipeline (potential replacement for SuperPoint/ALIKED extractors)

## Notes

- The "train a wildlife SuperPoint" framing is the long-term goal; the dense
  grid pipeline is both the means to get there (training data generation) and
  a viable standalone approach for smaller-scale matching.
- CSE (Continuous Surface Embeddings) is the more principled long-term solution
  since it bypasses 2D matching entirely, but requires 3D mesh templates per
  species. The dense grid approach works without any 3D priors.
