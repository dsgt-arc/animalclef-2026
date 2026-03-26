# Design: Fixed Mesh + Learned Pose Pipeline

**Status**: design (revised after review)
**Created**: 2026-03-26
**Author**: anthony

## Goal

Map sea turtle head images to a canonical UV texture using a fixed 3D mesh and
learned pose estimation. The UV texture captures the scute pattern in a
viewpoint-invariant representation for re-identification.

## What we learned from MagicPony

MagicPony's smoke test (50K iters, 5214 images) showed:

- **Pose estimation works** on this data — the model learned to assign different
  camera viewpoints to different images (verified via TB normal maps)
- **Shape learning doesn't work** on pre-cropped images — silhouette loss needs
  background separation that tight crops don't provide
- **Texture MLP is too smooth** — no scute detail preserved. We need direct pixel
  projection, not a learned texture function

**What we keep from MagicPony:**

| Component | MagicPony | Our Pipeline | Reuse? |
|-----------|-----------|-------------|--------|
| DINO-ViT-S/8 encoder (frozen) | Image features for all heads | Same | Yes |
| Pose prediction MLP | quadlookat, 4 hypotheses | Same architecture, warm-started | Yes |
| nvdiffrast rendering | Differentiable rasterization | For texture projection | Yes |
| DMTet shape network | Learned SDF → mesh | **Replace with fixed mesh** | No |
| Instance deformation | Per-image vertex displacement | **Drop** (fixed mesh) | No |
| Articulation / skinning | Bone rotations | **Drop** (rigid) | No |
| Texture MLP | Learned color per 3D point | **Replace with pixel projection** | No |
| Silhouette loss | Mask supervision | **Drop** (no shape to learn) | No |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        TRAINING                                 │
│                                                                 │
│  ┌──────────────┐   DINO-ViT-S/8    ┌─────────────┐           │
│  │ head crop    │──(frozen)────────▶│ patch feats  │           │
│  │ 256×256      │                   │ + CLS token  │           │
│  └──────┬───────┘                   └──────┬───────┘           │
│         │                                  │                    │
│         │                         ┌────────▼────────┐          │
│         │                         │  Pose MLP        │          │
│         │                         │  3-4 hypotheses  │          │
│         │                         │  warm-started    │          │
│         │                         │  from orientation│          │
│         │                         │  label bin       │          │
│         │                         └────────┬─────────┘          │
│         │                                  │                    │
│         │  ┌───────────────────┐           │                    │
│         │  │  Fixed mesh       │           │                    │
│         │  │  + cylindrical UV │           │                    │
│         │  └────────┬──────────┘           │                    │
│         │           │                      │                    │
│  ┌──────▼───────────▼──────────────────────▼──────────┐        │
│  │  For each hypothesis:                               │        │
│  │  nvdiffrast rasterize → per-pixel UV coords         │        │
│  │  → sample input image → UV texture map              │        │
│  └──────────────────────┬─────────────────────────────┘        │
│                         │                                       │
│              ┌──────────▼───────────────┐                      │
│              │  Training losses:         │                      │
│              │                           │                      │
│              │  PRIMARY:                 │                      │
│              │  Texture consistency —    │                      │
│              │  same identity, diff view │                      │
│              │  → UV textures should     │                      │
│              │  match in overlap regions │                      │
│              │                           │                      │
│              │  BOOTSTRAP:               │                      │
│              │  Orientation classif. —   │                      │
│              │  predicted pose → 7-class │                      │
│              │                           │                      │
│              │  REGULARIZER:             │                      │
│              │  Pose smoothness —        │                      │
│              │  stay near label bin      │                      │
│              └───────────────────────────┘                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        INFERENCE                                │
│                                                                 │
│  head crop → DINO → pose MLP → best hypothesis                 │
│           → rasterize fixed mesh at predicted pose              │
│           → project image pixels onto UV                        │
│           → canonical UV texture map (256×256)                  │
│           + visibility mask (which UV regions have data)        │
│                                                                 │
│  Compare UV textures only in overlapping visible regions        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Key Design Decisions

### 1. Fixed mesh: half-ellipsoid (upgradeable)

Start with a half-ellipsoid, upgrade if needed.

**Important caveat**: mesh error and pose error interact multiplicatively. A
slightly wrong mesh with perfect pose gives consistent UV distortion. But a
slightly wrong mesh with imperfect pose gives inconsistent distortion across
views. We need pose to be good enough that this interaction is small.

**Where an ellipsoid breaks down:**
- The beak protrudes ~30% beyond where an ellipsoid ends
- Pixels on the beak get projected to the wrong UV region (mixed with cheek)
- Self-occlusion is wrong near the beak
- Fold-overs: two real surface points may map to the same UV coordinate

**Mesh progression (upgrade path without changing the pipeline):**

| Level | Shape | Params | When to use |
|-------|-------|--------|-------------|
| 0 | Half-ellipsoid | 3 radii | Start here — validate with manual projection test |
| 1 | Ellipsoid + cone beak | 3 radii + cone angle/length | If beak area is a mess in UV |
| 2 | Sculpted (Blender) | ~100 vertices | If fine detail matters |
| 3 | 3D scan (online) | Full resolution | If a loggerhead scan exists |

Parameterized by 3 radii (width, height, depth). Start with (1.0, 0.8, 1.3) —
wider than tall, elongated in the beak direction.

**UV parameterization**: cylindrical projection, same as experiment 002:
```
u = atan2(z, x) / pi  → [-1, 1] mapped to [0, 1]
v = y / extent         → [-1, 1] mapped to [0, 1]
```

### 2. Pose prediction: warm-started multi-hypothesis

Keep MagicPony's multi-hypothesis architecture but warm-start with orientation
labels. This gives us the proven mechanism with much faster convergence.

**MagicPony's approach** (what we ran):
- 4 hypotheses over full 360° sphere, no prior
- Takes thousands of iterations to resolve left/right ambiguity
- Learns entirely from silhouette + RGB reconstruction

**Our approach** — orientation-seeded hypotheses:
- Orientation labels resolve coarse ambiguity (left vs right vs top)
- 3-4 hypotheses explore within the ~40° range of each label bin
- Texture consistency loss picks the best and refines to sub-bin precision

For a "left" image (label says azimuth ~90°):
```
Hypothesis 1: az=70°, el=-5°     (lower-left)
Hypothesis 2: az=90°, el=5°      (center-left)
Hypothesis 3: az=110°, el=-5°    (upper-left)
→ render all 3, score by texture consistency with other views → refine
```

Search space is ~40° instead of 360°. Converges in minutes, not hours.

**Pose parameterization must include roll (in-plane rotation).**
Underwater photography has arbitrary camera roll. A "left" view rotated 30°
clockwise would misalign UV textures vertically without roll correction.
Parameterize as (azimuth, elevation, roll) — 3 DoF.

**Architecture** (from MagicPony, ~150 lines):
- **Input**: DINO-ViT-S/8 patch features + CLS token
- **quadlookat representation**: predicts (look_at_point, camera_position)
  rather than Euler angles. More stable for optimization.
- **Hypothesis selection**: score by texture consistency, not RGB round-trip
- **Initialization**: seed hypothesis centers from orientation label mapping

### 3. Orientation labels as pose supervision

The dataset provides 7 orientation labels per image. These form a coarse
2D grid over (azimuth, elevation):

```
              top (10%)
             / | \
   topleft  /  |  \  topright
   (16%)   /   |   \  (18%)
          /    |    \
   left ---- front ---- right
   (30%)    (1.4%)     (25%)

          down (0.4%)
```

Approximate mapping to continuous angles:

| Label | Azimuth | Elevation | Count | % |
|-------|---------|-----------|-------|---|
| left | 90° | 0° | 2,552 | 30% |
| right | 270° | 0° | 2,144 | 25% |
| topleft | 90° | 30° | 1,354 | 16% |
| topright | 270° | 30° | 1,490 | 18% |
| top | 180° | 60° | 834 | 10% |
| front | 180° | 0° | 118 | 1.4% |
| down | 180° | -30° | 34 | 0.4% |

These are approximate — "left" could be 60°–120° (std ~20-25°). The
hypothesis mechanism explores within each bin.

**Note**: "front" and "down" have almost no data (118 and 34 images). The
pose network will be poorly calibrated for these. Consider merging "down"
into "front" or excluding these orientations.

### 4. Training losses

**Why NOT RGB round-trip loss**: For a fixed mesh with correct pose, the
round-trip (image → UV → re-render from same pose) is **identically zero**.
Every pixel writes to a UV location and reads back from the same one. This
loss only signals whether the mesh covers the right image region — it's a
weak pose visibility signal, not a texture quality signal. We do not use it.

**Phase 1: Supervised pose bootstrap (fast, minutes)**

- Orientation classification: DINO features → 7-class cross-entropy
- Gets the pose network into the right ~40° bin
- Can also regress to approximate (azimuth, elevation) angles

**Phase 2: Self-supervised pose refinement via texture consistency (hours)**

**Primary loss: Texture consistency (identity-supervised)**
For pairs of images from the same identity with different orientations:
1. Project both to UV → two UV textures + two visibility masks
2. Compute overlap mask (UV regions visible in both views)
3. L1 loss on overlapping regions only
4. If overlap < threshold, skip this pair (e.g., left vs right have no overlap)

This is the **only loss that refines pose beyond the orientation bins**.
It requires identity labels (available for train set, 438 identities).

**Auxiliary: Orientation classification (retained as regularizer)**
Keep the 7-class loss with low weight to prevent pose drift.

**Hypothesis selection**: Score each hypothesis by its texture consistency
with other views of the same identity, not by RGB round-trip.

### 5. Known limitations

**Left/right non-overlap**: Left-facing and right-facing views of the same
turtle show entirely different surface regions. The UV textures have zero
overlapping content. This means:
- 3D doesn't help for cross-side matching (55% of image pairs)
- For cross-side pairs, fall back to 2D embedding (DINO/ArcFace)
- 3D helps for same-side pairs at different angles (e.g., left vs topleft)

**In-plane rotation**: Addressed by adding roll to pose parameterization.

**Background contamination**: No SAM masks in this pipeline. Pixels near
crop edges may include water/sand. Consider: (a) mask edges based on mesh
silhouette, or (b) soft weighting that downweights pixels near image borders.

**Lighting variation**: Different images have different underwater illumination.
Apply CLAHE or histogram normalization to UV textures before comparison.

**Small images**: ~33% of images are <128px. UV textures from these will be
blurry. Weight them lower in multi-view fusion, or exclude from texture
consistency pairs.

**Test set inference**: Test images have no identity labels and no paired views.
Each test image produces a single UV texture from a single predicted pose.
No multi-view fusion possible. Re-ID is purely single-view UV comparison.

### 6. What we DON'T need

- Silhouette/mask loss — no shape to learn
- SDF regularization — no SDF
- Deformation network — fixed mesh
- Articulation — rigid
- Texture MLP — direct pixel projection
- SAM masks — not needed (but edge masking may help)
- RGB round-trip loss — degenerate for fixed mesh

## Components to build

| File | Lines | Source | Description |
|------|-------|--------|-------------|
| `mesh.py` | ~60 | New | Half-ellipsoid mesh + cylindrical UV |
| `pose.py` | ~200 | Extract from MagicPony `InstancePredictorBase` | DINO encoder + pose MLP + quadlookat + hypothesis selection |
| `project.py` | ~150 | New, uses nvdiffrast | Rasterize mesh → UV coords → sample image → UV texture + visibility mask |
| `train.py` | ~250 | New | Two-phase training: orientation bootstrap + texture consistency |
| `match.py` | ~100 | New | Compare UV textures with visibility-masked overlap + 2D fallback |
| `cli.py` | ~100 | Extend existing | Commands: train-pose, project, match, evaluate |

**Total: ~860 lines of new code**

## What we reuse from vendor/3DAnimals (via sys.path)

- `model.networks.encoders.ViTEncoder` — frozen DINO-ViT-S/8
- `model.render.render` — nvdiffrast rendering utilities
- `model.render.mesh.Mesh` — mesh data structure
- `model.render.util` — camera projection utilities

## Validation checkpoints

1. **Manual projection test (no training needed)**: Pick 5 images with known
   orientations, set camera pose from the label mapping, project onto the
   ellipsoid, render the UV map. Do the scute patterns appear? **This is the
   go/no-go gate for the whole approach.**

2. **Pose regression works**: train on orientation labels, predict for
   held-out images → does predicted azimuth match the label?

3. **UV consistency across views**: same turtle, same-side views (e.g.,
   left + topleft) → do UV textures show the same scutes in the same position?

4. **Re-ID improvement**: UV matching ARI > WildFusion baseline (0.206)?

5. **Comparison**: Does this beat ArcFace trained directly on crops? If not,
   the 3D detour isn't justified.

## Risk assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Pose estimation too coarse | Medium | High | Warm-start from labels, refine with texture consistency |
| Ellipsoid too simple | Low-Medium | Medium | Upgrade path; validate with manual projection first |
| Left/right non-overlap | Certain | Medium | 2D fallback for cross-side matching |
| UV texture too noisy | Medium | Medium | CLAHE normalization, multi-view fusion for train set |
| Doesn't beat 2D baseline | Medium | High | Run ArcFace baseline first to set the bar |
| In-plane rotation | High | Medium | Include roll in pose parameterization |
| Background contamination | Medium | Low | Edge masking or soft border weighting |
| Small images (< 128px) | High | Low | Weight lower in matching, exclude from consistency pairs |
