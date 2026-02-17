# Concept: Sea Turtle Re-ID Strategy — 3D Head Model + Scale Keypoint Matching

**Status**: developing
**Created**: 2026-02-17
**Updated**: 2026-02-17

## Idea

Sea turtle (loggerhead, *Caretta caretta*) re-identification focuses on the
**head as a rigid body**. Unlike deformable species, the turtle head has a
fixed arrangement of **facial scutes (scales)** that are unique per individual
and stable over time. The strategy:

1. Build or adapt a **3D head model** to normalize head pose
2. Extract **pose keypoints** (beak tip, eyes, scale junctions)
3. Detect and match **scale-pattern keypoints** in canonical head space

```
Image → Head Detection → Pose Keypoints (beak, eyes, scale edges)
     → Canonical Head Texture → SuperPoint/SIFT Matching → Gallery/Cluster
```

## Motivation

### Why head-based re-ID

- Facial scutes are the primary identification feature used by marine
  biologists — analogous to human fingerprints
- The head is approximately **rigid** (no deformation problem like lynx)
- Scale edges create strong, stable keypoints ideal for SIFT/SuperPoint
- The carapace (shell) is also unique but often partially occluded by water,
  algae, or viewing angle

### Dataset characteristics

| Property | Value |
|----------|-------|
| Train images | 8,729 |
| Test images | 500 |
| Train identities | 438 |
| Median images/identity | 13 |
| Dominant orientations | left (29%), right (25%), top-angles (33%), top (10%) |
| Image quality | Variable (mixed sources, some thumbnails 1-8KB) |

This is the **largest and richest** dataset in the competition. The diversity
of viewpoints (54% lateral, 42% overhead/angled) means we need a view-aware
approach — head features are visible in lateral views, shell patterns in
overhead views.

### Why 3D helps even for a rigid body

- Different viewpoints foreshorten the face differently
- A 3D model lets us project the same canonical texture from any viewpoint
- Pose normalization turns a multi-view matching problem into a single
  canonical-view matching problem

## Method

### Stage 1: Head Detection and Cropping

1. **Object detection**: Detect turtle head bounding box
   - Options: YOLOv8 fine-tuned on turtle heads, or crop-based approach using
     head-shoulder region from full-body detection
   - For overhead views, detect shell outline and infer head position
2. **Crop and resize**: Standardize head crop to 256×256

### Stage 2: Pose Keypoint Detection

Define semantic keypoints for the turtle head:
- **Beak tip** (ventral point of upper jaw)
- **Left eye center** and **right eye center**
- **Left tympanum** (ear region) and **right tympanum**
- **Scale triple junctions** (where 3 scute edges meet — these are the most
  stable landmarks)

Training approach:
- Annotate 50-100 images with keypoints manually
- Train a lightweight keypoint detector (HRNet or similar)
- OR use SuperAnimal foundation model if it covers turtles

### Stage 3: Canonical Head Texture via 3D Model

**Option A — Simplified 3D approach**:
- Model the head as an ellipsoid or low-poly mesh
- Use keypoint correspondences to fit pose (PnP solver)
- Project image texture onto canonical mesh surface
- Render from canonical viewpoint (frontal or lateral)

**Option B — Fauna3D-style approach**:
- Adapt Fauna3D for turtle head (may need fine-tuning since turtles aren't in
  the training set, but the SBSM architecture can learn new shapes)
- Extract UV texture of head region
- More accurate but heavier

**Option C — 2D pose normalization (lighter)**:
- Use detected keypoints to compute affine/TPS warp to canonical layout
- Less accurate than 3D but faster and simpler
- May suffice given the head is approximately planar from most views

### Stage 4: Scale-Pattern Matching

Once head texture is pose-normalized:

1. **Keypoint extraction**: SuperPoint or ALIKED on canonical head texture
   - Scale edges create strong gradient features — excellent for local
     descriptors
   - Increase keypoint budget to 1024-2048 (high texture density)
2. **Matching**: LightGlue for pairwise correspondence
3. **Scoring**: Number of inlier matches after geometric verification

For overhead/shell views (no head visible):
- Fall back to shell pattern matching using global descriptors
- Or extract carapace scute pattern via similar keypoint approach

### Stage 5: Gallery Match + Clustering

Same hybrid strategy as other species:
1. Match test images against gallery identities (calibrated similarity)
2. Cluster unmatched test images with HDBSCAN
3. Handle the lateral/overhead view split — images of the same turtle from
   different viewpoints should still cluster together via multi-view matching

### View-Aware Strategy

The dataset has a nearly even split between lateral and overhead views:

```
Lateral views (54%):  Head scales visible → head-based matching
Overhead views (42%): Shell pattern visible → carapace-based matching
Other (4%):           Front/down → try both
```

**Key challenge**: Connecting lateral and overhead views of the same individual.
Options:
- Match via global descriptor bridge (MegaDescriptor sees both views)
- If some individuals have both lateral and overhead training images, learn a
  cross-view embedding
- Use the 3D model to predict what the head/shell would look like from the
  other viewpoint

## Open Questions

- What fraction of test images show the head clearly enough for head-based
  matching?
- Are the 1-8KB test images (thumbnails?) usable at all, or should they be
  treated as degraded?
- Can we use the existing HotSpotter or I3S software directly on turtle
  scutes?
- Is a separate carapace matching pipeline needed, or do global descriptors
  handle overhead views well enough?
- How many keypoint annotations are needed to train a reliable head pose
  detector?
- Does the date metadata enable temporal consistency checks (same individual
  more likely at same site on nearby dates)?

## Testable Hypotheses

1. **Head-based matching > global descriptors on lateral views**: Local
   keypoint matching on pose-normalized head crops will produce higher ARI
   than MegaDescriptor alone for the lateral-view subset

2. **Scale edges are ideal keypoints**: SuperPoint on turtle head will produce
   2-3× more reliable matches than on lynx fur, due to strong edge features

3. **2D normalization may suffice**: Given head rigidity, affine warping via
   3-4 keypoints will achieve >90% of the accuracy of full 3D projection

4. **View bridging is the bottleneck**: The main source of ARI loss will be
   failure to connect lateral and overhead views of the same individual, not
   within-view matching errors

5. **Gallery matching dominates**: With 438 train identities and rich per-
   identity coverage (median 13 images), most test images will match to known
   gallery individuals

## Connections

- **Related to**:
  - [AnimalCLEF 2026 clustering task](animalclef2026-clustering-task.md)
  - [Canonical representations](canonical-representations-for-animal-reid.md)
  - [Local feature matching for wildlife](local-feature-matching-for-wildlife.md)
  - [Strategy: Lynx re-ID](strategy-lynx-reid.md) (similar 3D approach, but
    deformable)
  - [Strategy: Horned lizard re-ID](strategy-horned-lizard-reid.md) (similar
    scale-based features)
- **Based on**:
  - [Groth algorithm for whale shark identification](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/j.1365-2664.2005.01117.x) — same triangle
    matching principle applies to turtle scutes
  - Sea turtle facial scale identification (established marine biology method)
- **Could lead to**: Lightweight turtle head pose detector, cross-view
  embedding for lateral↔overhead bridging

## Notes

### Why not just use global descriptors?

SeaTurtleID2022 is the largest dataset (8,729 train images, 438 identities)
with the best per-identity coverage. A pure MegaDescriptor + WildFusion
approach (experiment 004) may already perform well here. The 3D head approach
is an **enhancement** for difficult cases:
- Query from unusual angle not represented in gallery
- Low-resolution images where global descriptors are noisy
- Cross-view matching (lateral query, only overhead gallery images)

### Existing tools for turtle re-ID

Marine biologists have used photo-ID on sea turtles for decades:
- **Left/right head profiles** are the standard ID method
- Scale patterns are catalogued by hand in many monitoring programs
- Automated systems exist (e.g., [Spot the match](https://frontiersinzoology.biomedcentral.com/articles/10.1186/1742-9994-4-2))

### Priority

Given this is the largest dataset and global descriptors may already work well,
this species may benefit most from a **strong baseline first** (WildFusion
pipeline from exp 004), with the 3D head approach as a second-pass refinement.
