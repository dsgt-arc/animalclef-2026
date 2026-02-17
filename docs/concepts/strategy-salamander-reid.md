# Concept: Salamander Re-ID Strategy — Photo-Type Clustering + Multi-Region Features

**Status**: developing
**Created**: 2026-02-17
**Updated**: 2026-02-17

## Idea

Salamander re-identification (fire salamander, *Salamandra salamandra*) is
tricky because the dataset contains **two fundamentally different photo types**
that need different strategies:

1. **Face/gill close-ups**: Emphasizing the head region with distinctive gill
   openings and facial markings — small dark holes in the gill area that
   resemble "sneaker breathing holes"
2. **Full-body dorsal views**: Showing the entire yellow-on-black dorsal
   pattern from above

Additionally, some images show salamanders **held in hand** (emphasizing the
face), while others are on natural substrate. The strategy must **cluster by
photo type first**, then apply type-specific feature extraction:

```
Image → Photo Type Classification (face vs body)
     → Face path: Gill patch detection → Hole pattern matching
     → Body path: Segmentation → Pose keypoints → Canonical unwrap → Spot matching
```

## Motivation

### Why this species is tricky

- **587 identities** across only 1,388 training images — median 1 image per
  identity (53% are singletons!)
- Extremely sparse per-identity data makes gallery matching fragile
- Two standardized views: **top (57%)** and **right lateral (43%)**
- The two views show completely different features (dorsal pattern vs face/
  gill structure) — cross-view matching is hard
- Controlled protocol photography but still variable backgrounds (hands,
  natural substrate)

### Photo type matters

The face close-ups and full-body shots contain different identity signals:

| Photo Type | Identity Features | % of Dataset |
|------------|-------------------|--------------|
| Top/dorsal | Yellow spot pattern on black body | ~57% |
| Right lateral | Gill openings, facial markings, flank pattern | ~43% |
| In-hand | Variable — face or body depending on grip | subset |

Applying the same feature extractor to both types throws away discriminative
information. A type-aware pipeline extracts the right features from each type.

### The gill patch hypothesis

The distinctive dark openings (parotoid glands/gill slits) near the head
appear to be individually unique — like the pattern of holes in a sneaker's
ventilation panel. These create a small, reliable set of landmark points that
could be matched across face-view images of the same individual.

## Method

### Stage 1: Photo Type Classification

1. **Binary classifier**: face-view vs body-view
   - Simple ResNet/EfficientNet classifier, or rule-based on aspect ratio +
     head detector confidence
   - Could also use the `orientation` metadata directly: `top` = body view,
     `right` = face/lateral view
2. **In-hand detection**: Optionally flag images where a human hand is present
   (affects background removal strategy)

### Stage 2A: Face/Lateral View Pipeline

For images showing the head and gill region:

1. **Head/gill region detection**: Crop to head + neck area
2. **Gill hole detection**: Detect the dark circular openings
   - Blob detection (LoG, DoG) tuned for dark spots on lighter tissue
   - Or train a small keypoint detector on annotated gill landmarks
3. **Feature extraction on face crop**:
   - SuperPoint/ALIKED keypoints focused on gill region
   - Global descriptor (MegaDescriptor) on head crop
4. **Gill hole pattern matching**: If enough holes are detected, use relative
   positions as a fingerprint (similar to triangle matching for spots)

### Stage 2B: Full Body / Dorsal View Pipeline

For dorsal (top-down) views showing the yellow pattern:

1. **Foreground/background segmentation**:
   - SAM or U-Net to separate salamander from substrate/hand
   - Critical: hands and natural backgrounds contain confounding texture
2. **Body part segmentation** (head, torso, tail, limbs):
   - Keypoint detection: nose, tail tip, limb joints (4-6 points)
   - Or semantic segmentation into body regions
   - Purpose: enable part-aligned matching (compare torso-to-torso, not
     torso-to-tail)
3. **Pose normalization → canonical 2D unwrap**:
   - Detect head and tail keypoints to establish body axis
   - Center and scale to standard length
   - "Unroll" the body into a straight canonical form (TPS warp along the
     body axis)
   - Result: a standardized dorsal strip showing yellow spots in canonical
     positions
4. **Yellow spot matching on canonical strip**:
   - Threshold to extract yellow regions (HSV color space)
   - Extract spot centroids
   - Match via SuperPoint on the canonical texture, or via Groth triangle
     matching on spot centroids

### Stage 3: Cross-View Bridging

The hardest part: connecting a face-view image to a body-view image of the
**same individual**.

Options:
- **Global descriptor bridge**: MegaDescriptor may capture enough shared
  signal between views (unlikely for such different views)
- **Shared identity embedding**: Train a multi-view embedding that maps both
  face and body views to the same space (needs paired training data — only 195
  identities have both views)
- **Transitive matching**: If individual A has images in both views, use the
  body-view to match other body-views and face-view to match other face-views,
  then link via identity
- **Accept the split**: For clustering, it may be acceptable to have separate
  face-clusters and body-clusters, then merge clusters that share gallery
  identities

### Stage 4: Gallery Match + Clustering

Given the extreme sparsity (53% singletons):
- Gallery matching confidence will be low for many identities
- Clustering of unmatched images becomes critical
- Consider lower matching thresholds + more aggressive clustering
- Or treat this as primarily a clustering problem (not gallery matching)

## Dataset Characteristics

| Property | Value |
|----------|-------|
| Train images | 1,388 |
| Test images | 689 |
| Train identities | 587 |
| Median images/identity | 1 (!) |
| Max images/identity | 12 |
| Identities with both views | 195 (33%) |
| Identities with only top | 303 (52%) |
| Identities with only right | 89 (15%) |

### The sparsity problem

This dataset is fundamentally different from the others:
- Most identities have **1 training image** — no multi-view gallery
- Gallery matching reduces to 1-shot learning for most individuals
- The test set (689 images) is nearly half the size of training — many test
  individuals are likely new (not in gallery)
- **Clustering is probably more important than gallery matching here**

## Open Questions

- Are the gill openings truly individually unique, or just species-variable?
  (Need to verify across multiple images of same individual)
- Can the dorsal yellow pattern alone distinguish 587+ individuals, or is it
  too similar across individuals?
- What fraction of test images are face-view vs body-view?
- How well does MegaDescriptor already perform on this species?
  (If >80% ARI, sophisticated species-specific methods may not be worth it)
- Is the body flexible enough that TPS warping is insufficient — do we need
  3D? (Probably not for dorsal views where the body is roughly planar)
- Can we augment the sparse gallery with synthetic views (e.g., horizontal
  flip to create pseudo right-from-left)?

## Testable Hypotheses

1. **Photo-type-aware features > single extractor**: Applying face-specific
   features to face images and body-specific features to body images will
   produce higher ARI than a single global descriptor applied to all

2. **Dorsal pattern unwrapping helps**: Straightening the body axis via TPS
   warp will improve spot-pattern matching accuracy by 5-10% vs matching on
   raw images

3. **Gill holes are identity-discriminative**: The pattern of dark openings
   near the head carries individual identity signal, not just species signal

4. **Clustering > gallery matching for this dataset**: Given 53% singletons,
   clustering all test images together (ignoring the sparse gallery) will
   produce comparable or better ARI than attempting gallery matching first

5. **Cross-view bridging is the bottleneck**: Failure to connect face and body
   views of the same individual will be the dominant source of ARI loss

6. **Color thresholding on dorsal views is sufficient for spot extraction**:
   Simple HSV thresholding to isolate yellow spots will capture >90% of the
   pattern, without needing learned detectors

## Connections

- **Related to**:
  - [AnimalCLEF 2026 clustering task](animalclef2026-clustering-task.md)
  - [Canonical representations](canonical-representations-for-animal-reid.md)
  - [UV unwrapping for deformable animals](uv-unwrapping-deformable-animals.md)
  - [Local feature matching for wildlife](local-feature-matching-for-wildlife.md)
  - [Strategy: Lynx re-ID](strategy-lynx-reid.md) (similar canonical unwrap concept)
  - [Strategy: Horned lizard re-ID](strategy-horned-lizard-reid.md) (similar
    spot/pattern matching)
- **Based on**:
  - I3S Pattern+ for amphibian identification
  - [Wild-ID SIFT-based matching](https://www.semanticscholar.org/paper/An-astronomical-pattern-matching-algorithm-for-of-Arzoumanian-Holmberg/d6d7ddc0303b7342a9ae52622bec382d85756036) — salamanders are a validated species
  - Pattern-based amphibian re-ID literature (95-99%+ accuracy reported)
- **Could lead to**: Gill pattern annotation campaign, multi-view embedding
  training, body-axis straightening pipeline

## Notes

### Pelage unwrapping analogy

The dorsal view pipeline is essentially a 2D version of the pelage unwrapping
approach:
- Instead of 3D UV unwrapping (overkill for a top-down view of a flat body),
  we do 2D pose normalization
- The body is treated as a planar strip that can be "unrolled" by
  straightening the spine
- This is much simpler than the 3D Fauna approach needed for lynx

### Comparison with existing amphibian re-ID

The existing literature reports very high accuracy on fire salamanders:

| Method | Accuracy | Notes |
|--------|----------|-------|
| I3S Pattern+ | 95%+ | SURF keypoints on belly |
| Wild-ID | 99%+ | SIFT on belly/dorsal |
| EfficientNetV2 | 99.86% | Trained on giant salamander |

But these methods assume:
- Standardized belly/dorsal photos (our dataset has mixed face/body)
- Clean backgrounds (ours include hands, soil, leaves)
- Larger per-identity sample sizes than our 1-image median

### Priority

Given the sparsity, this species may benefit most from:
1. Strong global descriptor baseline (MegaDescriptor + WildFusion)
2. Photo-type-aware cropping (head crop for lateral, body crop for dorsal)
3. HDBSCAN clustering with conservative merge thresholds
4. Advanced spot/gill matching as a second-pass refinement
