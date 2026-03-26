# Design: Fixed Mesh + Learned Pose Pipeline

**Status**: design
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
| Pose prediction MLP | quadlookat, 4 hypotheses | Same architecture | Yes |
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
│  ┌──────────┐   DINO-ViT-S/8    ┌─────────────┐               │
│  │ head crop│──(frozen)────────▶│ patch feats  │               │
│  │ 256×256  │                   │ + CLS token  │               │
│  └──────────┘                   └──────┬───────┘               │
│                                        │                        │
│                               ┌────────▼────────┐              │
│                               │  Pose MLP        │              │
│                               │  (from MagicPony)│              │
│                               │                  │              │
│                               │  4 hypotheses:   │              │
│                               │  each predicts   │              │
│                               │  (R, t) camera   │              │
│                               └────────┬─────────┘              │
│                                        │                        │
│                    ┌───────────────────┐│┌───────────────────┐   │
│                    │  Fixed half-      │││  Input image      │   │
│                    │  ellipsoid mesh   │││  (real pixels)    │   │
│                    │  + cylindrical UV │││                   │   │
│                    └────────┬──────────┘│└────────┬──────────┘   │
│                             │           │         │              │
│                    ┌────────▼───────────▼─────────▼──────────┐   │
│                    │  nvdiffrast: rasterize mesh at each     │   │
│                    │  hypothesis pose → per-pixel UV coords  │   │
│                    │  → sample input image at visible pixels │   │
│                    │  → UV texture map per hypothesis        │   │
│                    └────────────────────┬────────────────────┘   │
│                                        │                        │
│                              ┌─────────▼──────────┐             │
│                              │  Training losses:   │             │
│                              │                     │             │
│                              │  1. RGB recon loss: │             │
│                              │     render UV tex   │             │
│                              │     back to image   │             │
│                              │     space, compare   │             │
│                              │     to input         │             │
│                              │                     │             │
│                              │  2. Texture         │             │
│                              │     consistency:    │             │
│                              │     same identity,  │             │
│                              │     different view  │             │
│                              │     → similar UV    │             │
│                              │                     │             │
│                              │  3. Orientation     │             │
│                              │     classification: │             │
│                              │     predicted pose  │             │
│                              │     → 7-class label │             │
│                              └─────────────────────┘             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        INFERENCE                                │
│                                                                 │
│  head crop → DINO → pose MLP → best hypothesis                 │
│           → rasterize fixed mesh at predicted pose              │
│           → project image pixels onto UV                        │
│           → canonical UV texture map (256×256)                  │
│                                                                 │
│  Two UV maps of same individual from different views            │
│  should show the same scute pattern                             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Key Design Decisions

### 1. Fixed mesh: half-ellipsoid (upgradeable)

Start with a half-ellipsoid, upgrade if needed. The key insight is that mesh
fidelity affects UV **distortion** but not UV **consistency**. A slightly wrong
mesh means scute patterns are warped in UV space, but the warp is the same
across all images — so matching still works with warped patterns.

**Where an ellipsoid breaks down:**
- The beak protrudes ~30% beyond where an ellipsoid ends
- Pixels on the beak get projected to the wrong UV region (mixed with cheek)
- Self-occlusion is wrong near the beak (mesh thinks it's visible when it's
  hidden behind the beak in the real geometry)

**Mesh progression (upgrade path without changing the pipeline):**

| Level | Shape | Params | When to use |
|-------|-------|--------|-------------|
| 0 | Half-ellipsoid | 3 radii | Start here — test if UV textures are recognizable |
| 1 | Ellipsoid + cone beak | 3 radii + cone angle/length | If beak area is a mess in UV |
| 2 | Sculpted (Blender) | ~100 vertices | If fine detail matters |
| 3 | 3D scan (online) | Full resolution | If a loggerhead scan exists |

Start with Level 0. Inspect UV textures. If the scute patterns are
recognizable and consistent across views of the same individual, the
ellipsoid is good enough. If the beak region is garbled, upgrade to Level 1.

Parameterized by 3 radii (width, height, depth). Start with (1.0, 0.8, 1.3) —
wider than tall, elongated in the beak direction (matches the orientation grid).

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
- RGB round-trip loss picks the best and refines to sub-bin precision

For a "left" image (label says azimuth ~90°):
```
Hypothesis 1: az=70°, el=-5°     (lower-left)
Hypothesis 2: az=90°, el=5°      (center-left)
Hypothesis 3: az=110°, el=-5°    (upper-left)
→ render all 3, pick best reconstruction → refine
```

Search space is ~40° instead of 360°. Converges in minutes, not hours.

**Architecture** (from MagicPony, ~150 lines):
- **Input**: DINO-ViT-S/8 patch features + CLS token
- **quadlookat representation**: predicts (look_at_point, camera_position)
  rather than Euler angles. More stable for optimization.
- **Hypothesis selection**: render each, pick lowest reconstruction error
- **Initialization**: seed hypothesis centers from orientation label mapping

We extract `cfg_pose` and the pose prediction code from
`InstancePredictorBase.py`.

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

These are approximate — "left" could be 60°–120°. But they're enough to
bootstrap pose estimation before self-supervised refinement.

### 4. Training losses (two-phase)

**Phase 1: Supervised pose bootstrap (fast, minutes)**

- Orientation cross-entropy: predicted (azimuth, elevation) → 7-class label
- Gets the pose network into the right ballpark
- Can also regress directly to the approximate angles above

**Phase 2: Self-supervised refinement (hours)**

**Loss A: RGB round-trip reconstruction (primary)**
For each pose hypothesis:
1. Rasterize fixed mesh at predicted pose → UV coordinates per pixel
2. Build UV texture by sampling input image at visible mesh pixels
3. Re-render the UV texture back from the same pose → predicted image
4. L1 loss: predicted image vs input image

This is a round-trip: image → UV → image. If the pose is wrong, the
round-trip image won't match. The orientation labels got us close,
now the reconstruction loss refines the continuous pose.

**Loss B: Texture consistency (identity-supervised)**
For pairs of images from the same identity:
- Project both to UV → two UV textures
- L1 loss on overlapping regions
This requires identity labels (available for train set). Stronger signal
than RGB reconstruction alone.

**Loss C: Orientation classification (retained as regularizer)**
Keep the 7-class loss as a weak regularizer during phase 2 to prevent
the pose network from drifting too far from reasonable viewpoints.

### 5. What we DON'T need

### 4. What we DON'T need

- Silhouette/mask loss — no shape to learn
- SDF regularization — no SDF
- Deformation network — fixed mesh
- Articulation — rigid
- Texture MLP — direct pixel projection
- SAM masks — not needed for fixed mesh pipeline

## Components to build

| File | Lines | Source | Description |
|------|-------|--------|-------------|
| `mesh.py` | ~50 | New | Half-ellipsoid mesh + cylindrical UV |
| `pose.py` | ~200 | Extract from MagicPony `InstancePredictorBase` | DINO encoder + pose MLP + quadlookat + hypothesis selection |
| `project.py` | ~150 | New, uses nvdiffrast | Rasterize mesh → UV coords → sample image → UV texture |
| `train.py` | ~200 | New | Training loop: RGB recon + orientation loss |
| `match.py` | ~80 | New | Compare UV textures for re-ID |
| `cli.py` | ~100 | Extend existing | Commands: train-pose, project, match, evaluate |

**Total: ~780 lines of new code** (vs MagicPony's ~5800 lines)

## What we reuse from vendor/3DAnimals (via sys.path)

- `model.networks.encoders.ViTEncoder` — frozen DINO-ViT-S/8
- `model.render.render` — nvdiffrast rendering utilities
- `model.render.mesh.Mesh` — mesh data structure
- `model.render.util` — camera projection utilities

We do NOT need to run MagicPony's training loop, Trainer, datasets, or
Hydra config. Our own training script is simpler.

## Validation checkpoints

1. **Mesh + UV works**: create half-ellipsoid, visualize UV parameterization,
   manually project a test image at a hand-chosen pose → does the UV texture
   show scute pattern?

2. **Pose regression works**: train on orientation labels, predict pose for
   held-out images → does predicted azimuth match the label?

3. **Round-trip reconstruction works**: image → UV → re-render → does the
   re-rendered image look like the input?

4. **UV consistency across views**: same turtle, different views → do the UV
   textures show the same scute pattern in the same UV location?

5. **Re-ID improvement**: UV matching ARI > WildFusion baseline (0.206)?

## Risk assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Pose estimation too coarse | Medium | High | Start with orientation labels, upgrade to self-supervised |
| Ellipsoid too simple | Low | Medium | The scute patterns are on a roughly convex surface |
| UV texture too noisy | Medium | Medium | Multi-view fusion for train identities |
| Doesn't beat 2D baseline | Medium | High | UV embeddings should capture pattern, not just global appearance |
| Occlusion at crop edges | High | Low | Visibility masks in UV space, compare only overlapping regions |
