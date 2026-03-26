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

### 1. Fixed mesh: half-ellipsoid

A half-ellipsoid (front hemisphere of a stretched sphere) is sufficient because:
- Loggerhead heads are roughly this shape
- We only see the front ~180° arc (no photos from behind the head)
- The exact geometry matters less than consistent UV mapping
- Can upgrade to a sculpted mesh later without changing the pipeline

Parameterized by 3 radii (width, height, depth). Start with (1, 1, 1.3) — slightly
elongated in the beak direction.

**UV parameterization**: cylindrical projection, same as experiment 002:
```
u = atan2(z, x) / pi  → [-1, 1] mapped to [0, 1]
v = y / extent         → [-1, 1] mapped to [0, 1]
```

### 2. Pose prediction: reuse MagicPony's architecture

MagicPony's pose head is well-designed for this problem:

- **Input**: DINO patch features + CLS token
- **Architecture**: `encoder_dino_patch_key` — attends to patch features,
  predicts camera parameters
- **quadlookat representation**: predicts (look_at_point, camera_position)
  rather than Euler angles. More stable for optimization.
- **4 hypotheses**: predicts 4 candidate poses per image, picks the one that
  best reconstructs the input. Handles the left/right ambiguity.
- **Learned pose probabilities**: starts uniform, converges to peaky distribution
  after `best_pose_start_iter`

We extract `cfg_pose` and the pose prediction code from
`InstancePredictorBase.py` — roughly 150 lines.

### 3. Training losses

**Loss 1: RGB reconstruction (primary)**
For each pose hypothesis:
1. Rasterize fixed mesh at predicted pose → UV coordinates per pixel
2. Build UV texture by sampling input image at visible mesh pixels
3. Re-render the UV texture back from the same pose → predicted image
4. L1 loss: predicted image vs input image

This is a round-trip: image → UV → image. If the pose is wrong, the
round-trip image won't match. This is similar to MagicPony's RGB loss but
with a fixed mesh instead of a learned one.

**Loss 2: Orientation classification (auxiliary)**
Predicted azimuth → 7-class cross-entropy against orientation labels.
Coarse but provides direct pose supervision to bootstrap training.

**Loss 3: Texture consistency (later)**
For pairs of images from the same identity:
- Project both to UV → two UV textures
- L1 loss on overlapping regions
This requires identity labels (available for train set). Stronger signal
than RGB reconstruction alone.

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
