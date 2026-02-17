# Concept: Lynx Re-ID Strategy — Fauna3D Pose + UV Spot Matching

**Status**: developing
**Created**: 2026-02-17
**Updated**: 2026-02-17

## Idea

Lynx re-identification is the hardest dataset in AnimalCLEF 2026 due to low
contrast, extreme pose variation, and poor image quality (camera traps). The
strategy uses **Fauna3D** to recover 3D pose and extract canonical UV texture
maps, then performs **spot-pattern matching in UV space** — either against a
gallery of known individuals or via unsupervised clustering of UV-space
keypoints.

The core pipeline:

```
Image → Contrast Enhancement → Fauna3D Pose Recovery → UV Texture Extraction
     → Spot Detection in UV Space → Gallery Match / Cluster
```

## Motivation

### Why this species is hard

- **77 identities** across 2,957 training images (median 17 imgs/identity)
- **85% left/right flank** views, but 15% are front/back/unknown
- Camera-trap images with extreme quality variation — low light, motion blur,
  partial occlusion by vegetation
- Lynx pelage is subtly spotted (not high-contrast like leopard), making
  pattern-based methods fragile without contrast enhancement
- Global descriptors (MegaDescriptor) struggle with the pose × quality
  variation

### Why Fauna3D is the right tool

- Already demonstrated on felines (experiment 002)
- Produces consistent UV coordinates across poses via the prior shape
- DMTet mesh gives adaptive resolution where texture detail exists
- Single-image inference — works on camera-trap stills

### Why UV-space matching helps

- Same spot appears at different pixel locations across poses, but at the
  **same UV coordinate** in canonical space
- Background contamination is factored out (only surface texture mapped)
- Local feature matching (SuperPoint/SIFT) in UV space is more discriminative
  because geometry is normalized

## Method

### Stage 1: Preprocessing

1. **Contrast enhancement**: Adaptive histogram equalization (CLAHE) to boost
   spot visibility in low-light images
2. **Segmentation**: SAM or species-specific mask to remove background
   - Critical lesson from experiment 002: background contamination (green
     vegetation) bleeds into UV textures without masking
3. **Quality filtering**: Flag images too degraded for 3D recovery (blur
   detection, resolution check)

### Stage 2: Fauna3D Pose Recovery

1. Run Fauna3D inference per image → mesh + UV coordinates + texture
2. Extract canonical UV texture map (256×256 or 512×512)
3. Store pose parameters (articulation angles) for view-consistency checks

Known constraints:
- Must `cd` to `vendor/3DAnimals/` for mesh data
- PyTorch 2.6+ needs `weights_only=False` for legacy checkpoints
- Variable vertex counts per image (DMTet adaptive resolution)

### Stage 3: Spot Detection in UV Space

Two parallel approaches:

**Approach A — Dense UV Matching**:
- Extract SuperPoint/ALIKED keypoints directly on the UV texture map
- Match keypoints between query and gallery UV textures via LightGlue
- Score = number of inlier matches (geometric verification is trivial in UV
  space since there's no perspective distortion)

**Approach B — Spot Landmark Triangles**:
- Detect spots in UV texture (blob detection, LoG filter, or learned detector)
- Form Delaunay triangulation of spot centroids
- Match triangles across images using the Groth algorithm:
  1. Form all 3-point triangles from spot coordinates
  2. Index by shape (side ratios, not absolute position)
  3. Vote: triangle pairs that agree on point correspondences reinforce matches
  4. Threshold on vote count for identity assignment
- Advantage: invariant to UV map rotation/scale ambiguity; robust to partial
  visibility (only need overlapping triangles)

### Stage 4: Gallery Match + Clustering

For **known individuals** (gallery matching):
1. Compute UV-space similarity between test image and all gallery images
2. Aggregate per-identity scores (max or mean across gallery images)
3. Assign to gallery identity if score exceeds calibrated threshold

For **new individuals** (discovery):
1. Build pairwise similarity matrix among unmatched test images
2. HDBSCAN clustering with `allow_single_cluster=True`
3. Assign cluster labels

### Fallback: Global Descriptor Fusion

For images where Fauna3D fails (extreme occlusion, too degraded):
- Fall back to MegaDescriptor-L-384 global features
- Fuse with WildFusion calibration (experiment 004 pipeline)

## Dataset Characteristics

| Property | Value |
|----------|-------|
| Train images | 2,957 |
| Test images | 946 |
| Train identities | 77 |
| Median images/identity | 17 |
| Dominant orientations | left (43%), right (41%) |
| Image quality | Low-moderate (camera traps) |

## Open Questions

- Does CLAHE provide enough contrast boost, or do we need a learned
  enhancement model?
- What fraction of images does Fauna3D successfully reconstruct? What's the
  failure rate on poor-quality camera-trap images?
- Is Approach A (dense matching) or B (triangle matching) more robust when UV
  textures have holes from self-occlusion?
- Should we fuse UV-space and image-space similarities, or treat UV as the
  sole signal?
- Can we use the N=4 sweet spot from experiment 003 (multi-view compositing)
  to build better gallery textures from multiple same-individual images?
- Do left-side and right-side spots provide independent identity signals, or
  must we match side-to-side?

## Testable Hypotheses

1. **Fauna3D UV matching > global descriptors**: UV-space local matching will
   produce higher per-species ARI than MegaDescriptor alone on lynx test set

2. **Contrast enhancement is critical**: CLAHE preprocessing will improve
   Fauna3D reconstruction quality (measured by texture sharpness) by >20%

3. **Triangle matching handles partial visibility**: Groth-style triangle
   voting will maintain accuracy when <50% of the canonical surface is visible,
   unlike dense matching which degrades linearly

4. **Multi-image composites improve gallery**: Compositing N=4 best UV
   textures per gallery individual will outperform single-image gallery

5. **Segmentation masking eliminates background contamination**: Applying SAM
   masks before UV extraction will eliminate the vegetation bleed observed in
   experiment 002

## Connections

- **Based on**:
  - [Experiment 002: Lynx Texture Stitching](../../users/anthony/experiments/002-lynx-texture-stitching/)
  - [Experiment 003: Gaussian Texture Fusion](../../users/anthony/experiments/003-gaussian-texture-fusion/)
  - [Canonical representations](canonical-representations-for-animal-reid.md)
  - [UV unwrapping for deformable animals](uv-unwrapping-deformable-animals.md)
- **Related to**:
  - [AnimalCLEF 2026 clustering task](animalclef2026-clustering-task.md)
  - [Local feature matching for wildlife](local-feature-matching-for-wildlife.md)
  - [Strategy: Sea turtle re-ID](strategy-sea-turtle-reid.md) (similar 3D approach)
- **Informs experiments**:
  - Potential experiment 005: Lynx UV-space re-ID evaluation
- **Could lead to**: Pose-conditioned similarity scoring, multi-view texture
  compositing for gallery enrichment

## Notes

### Lessons from Experiments 002 and 003

- Background contamination was the blocking issue in exp 002 — segmentation
  masking before UV extraction is non-negotiable
- Pose misalignment across views was confirmed in exp 003 — N=4 views is the
  sweet spot before spot patterns degrade from color conflict
- Dense UV mode produced best coverage; sparse UV missed flanks
- Cylindrical UV projection (`atan2(z,x)` for u, `y/extent` for v) works well
  for lynx body

### Image Quality Concerns

Many lynx images from the dataset are genuinely difficult:
- Heavy motion blur from camera trap trigger delay
- Nighttime infrared images with no color information
- Partial occlusion by branches, rocks
- Distant subjects with very few pixels on the animal

Strategy: classify images by quality tier, use Fauna3D on good-quality images,
fall back to global descriptors on poor ones. The gallery matching should
weight higher-quality gallery images more.
