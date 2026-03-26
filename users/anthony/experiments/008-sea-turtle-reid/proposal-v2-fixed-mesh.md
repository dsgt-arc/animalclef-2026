# Proposal v2: Sea Turtle Re-ID via Fixed Mesh + Learned Pose

**Status**: proposed
**Created**: 2026-03-26
**Author**: anthony

## Lessons from MagicPony Smoke Test

MagicPony (proposal v1) showed that:
1. **Pose estimation works** — the model learned to predict different viewpoints
   for different images (visible in TB normal maps and predicted RGB)
2. **Shape learning fails on tight crops** — silhouette loss needs the object to be
   smaller than the frame. SeaTurtleID2022 images are pre-cropped heads where the
   mask covers 80-90% of the frame, giving almost no shape signal
3. **The texture MLP produces blurry output** — no scute detail preserved
4. **Infrastructure works** — nvdiffrast, pytorch3d, DMTet, persistent venv,
   sbatch pipeline all operational

**Key insight**: We don't need to *learn* the turtle head shape. Turtle heads are
roughly the same shape across all loggerheads. What varies between individuals is
the **scute pattern** (texture), not the geometry. A fixed mesh is fine.

## Revised Approach: Fixed Mesh + Learned Pose + Direct Texture Projection

### Why this should work

1. **Fixed mesh eliminates the silhouette problem** — no shape learning needed,
   so tight crops are fine
2. **Pose estimation is the only learned component** — and MagicPony already
   showed it can learn this from the data
3. **Direct pixel projection preserves scute detail** — no texture MLP, just
   project real pixels onto the mesh via the estimated camera pose
4. **UV texture comparison is viewpoint-invariant** — the whole point of 3D

### Pipeline

```
OFFLINE (once):
  Fixed turtle head mesh (half-ellipsoid or 3D scan)
    → define canonical UV parameterization (cylindrical)

TRAINING:
  Head crops + orientation labels (7 classes)
    → train pose regressor: image → (azimuth, elevation)
    → or: self-supervised pose from DINO feature consistency

INFERENCE (per image):
  Head crop
    → predict pose (azimuth, elevation)
    → place fixed mesh at predicted pose
    → project image pixels onto mesh surface
    → sample projected colors in canonical UV space
    → output: UV texture map (e.g., 256×256 image)

RE-ID:
  Compare UV texture maps across images
    → local descriptors (SuperPoint/SIFT on UV maps)
    → or: learned embedding (small CNN on UV maps)
    → or: direct pixel correlation
    → cluster for ARI submission
```

### Diagram

```
                   ┌──────────────────────┐
                   │  Fixed turtle head   │
                   │  mesh (half-ellipsoid)│
                   │  + cylindrical UV    │
                   └──────────┬───────────┘
                              │
    ┌─────────────┐           │
    │ Head crop   │           │
    │ (256×256)   │           │
    └──────┬──────┘           │
           │                  │
    ┌──────▼──────┐           │
    │   Pose      │           │
    │  estimator  │           │
    │ → (az, el)  │           │
    └──────┬──────┘           │
           │                  │
    ┌──────▼──────────────────▼──────┐
    │  Project image pixels onto     │
    │  mesh at estimated pose        │
    │  → sample in canonical UV      │
    └──────────────┬─────────────────┘
                   │
            ┌──────▼──────┐
            │  UV texture │
            │  map (scute │
            │  pattern)   │
            └──────┬──────┘
                   │
            ┌──────▼──────┐
            │   Match /   │
            │   cluster   │
            │   → ARI     │
            └─────────────┘
```

## Open Research Questions

### 1. Fixed mesh: what shape?

Options (increasing fidelity):
- **Half-ellipsoid** — simplest, parameterized by 3 radii. ~5 minutes to create.
- **Loggerhead 3D scan** — search for existing turtle head 3D models online
  (Digital Life project, Sketchfab, TurboSquid). Pre-made, anatomically accurate.
- **MagicPony output** — despite the blob shape, the iter 35K mesh from our
  smoke test captures *some* head geometry. Could be usable as a rough prior.
- **Manual sculpt** — modify an ellipsoid in Blender to add beak, flatten top.
  ~30 minutes.

**Research needed**: Does mesh fidelity matter for UV texture quality? Compare
ellipsoid vs sculpted mesh on a few test images to see if scute patterns align.

### 2. Pose estimation: how to train?

**Option A: Supervised on orientation labels**
- 7 discrete classes → map to azimuth bins (e.g., left=90°, right=270°, etc.)
- Train classifier or regressor on DINO features
- Pro: simple, labels exist. Con: coarse (7 bins), no elevation, no in-plane rotation.

**Option B: Self-supervised from identity**
- Same individual from different views should produce consistent UV textures
- Train pose network to maximize UV texture similarity within identity
- Pro: continuous pose, uses identity supervision. Con: chicken-and-egg (need pose to get texture).

**Option C: DINO feature matching**
- DINO features are viewpoint-aware — similar patches have similar features
- Estimate relative pose between two images via DINO patch correspondence
- No training needed. Con: only relative pose, not absolute.

**Option D: Dense keypoint regression**
- Predict 2D locations of anatomical landmarks (beak, eyes, scale junctions)
- PnP solve against known 3D positions on the fixed mesh
- Pro: precise, interpretable. Con: needs keypoint annotations (could bootstrap from pose estimates).

**Recommendation**: Start with Option A (simple, fast), evaluate UV quality,
then try Option B if coarse bins aren't enough.

### 3. Texture projection: how to handle occlusion?

Not all of the mesh surface is visible from a given viewpoint. Options:
- **Single-view projection**: project what's visible, leave the rest empty.
  Compare only the overlapping UV regions between two images.
- **Multi-view fusion**: for training identities with multiple images, fuse
  projections from different views (weighted by view angle + sharpness).
  Same approach as experiment 002 lynx stitching.
- **Visibility mask**: store a binary mask alongside the UV texture indicating
  which regions have projected data. Only compare where both images have data.

### 4. UV matching: what metric?

- **Pixel MSE/SSIM** on overlapping UV regions — simplest
- **Local descriptors** (SuperPoint, SIFT) extracted from UV maps — handles
  small alignment errors
- **Learned embedding** — train a small CNN on UV textures with ArcFace loss
  using identity labels. Most powerful but needs the full pipeline working first.

### 5. Does 3D help at all vs 2D embeddings?

This is the fundamental question. If DINO embeddings on raw crops achieve ARI > 0.5,
the 3D detour may not be worth it. We should establish a 2D baseline first:
- Extract DINOv2 embeddings from all head crops
- kNN retrieval + clustering → ARI
- This takes 1 hour and gives us a number to beat

## Implementation Plan

### Phase 1: 2D baseline (1 day)
- [ ] Extract DINOv2 embeddings for all train + test images
- [ ] kNN retrieval → Rank-1 accuracy on train set
- [ ] Cluster test embeddings → ARI estimate
- **Go/no-go**: If ARI > 0.5, 3D may not add enough value

### Phase 2: Fixed mesh + supervised pose (2-3 days)
- [ ] Create fixed mesh (half-ellipsoid or find 3D scan)
- [ ] Define cylindrical UV parameterization
- [ ] Train pose regressor on orientation labels (7-class → azimuth)
- [ ] Implement texture projection: image + pose + mesh → UV map
- [ ] Visual inspection: do UV textures look right? Are scutes aligned?

### Phase 3: UV-based re-ID (2-3 days)
- [ ] Compare UV textures across views of same identity
- [ ] Implement matching metric (start with pixel correlation)
- [ ] Evaluate: does UV matching beat the 2D baseline?
- [ ] If yes: cluster test set, submit ARI

### Phase 4: Refinement (ongoing)
- [ ] Multi-view UV fusion for train identities
- [ ] Self-supervised pose refinement (Option B)
- [ ] Learned UV embeddings (ArcFace on UV maps)

## Files needed

| File | Lines | Description |
|------|-------|-------------|
| `src/turtle_reid/mesh.py` | ~60 | Fixed mesh creation + UV parameterization |
| `src/turtle_reid/pose.py` | ~100 | Pose regressor (DINO features → azimuth/elevation) |
| `src/turtle_reid/project.py` | ~120 | Texture projection: image + pose + mesh → UV map |
| `src/turtle_reid/match.py` | ~80 | UV texture comparison metrics |
| `src/turtle_reid/embed.py` | ~60 | DINOv2 embedding extraction (2D baseline) |
| `src/turtle_reid/cli.py` | ~100 | CLI commands: embed, project, match, evaluate |
| `scripts/train_pose.py` | ~80 | Train pose regressor |
| `scripts/baseline_2d.py` | ~60 | 2D embedding baseline |
