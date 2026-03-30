# Results: Sea Turtle Re-Identification

## Experiment v1: MagicPony Smoke Test (Unconstrained SDF)

**Job**: 5508368 (and earlier), ~41K/50K iters before crashes
**Checkpoint**: `artifacts/models/magicpony-smoke/`

MagicPony's free-form CoordMLP SDF produced a blob/ellipsoid with slight
asymmetry — not a recognizable turtle head. Root cause: tight crops (mask
coverage 80–90%) give almost no silhouette signal for shape learning.

- **Shape**: amorphous blob (see `exploration/canonical_mesh_iter35000.png`)
- **Pose estimation**: works — different viewpoints predicted for different images
- **Texture MLP**: too smooth, no scute detail
- **Conclusion**: shape learning doesn't suit pre-cropped images, but pose
  estimation and rendering infrastructure are reusable

![v1 canonical mesh](artifacts/exploration/canonical_mesh_iter35000.png)

---

## Experiment v3: Constrained Turtle SDF (9 Anatomical Parameters)

**Job**: 5837326 — 50K iters, 7h49m on RTX 6000, COMPLETED
**Checkpoint**: `artifacts/models/turtle-constrained/checkpoint50000.pth`

Replaced the free-form SDF with an analytic turtle head SDF parameterized by
9 anatomical values (head length/width/height, beak length/hook/width,
temporal bulge, top flatness). The SDF uses inverse coordinate warps
(snout extrusion, crown flattening, temporal bulge, posterior taper, beak hook)
evaluated against a simple ellipsoid. All differentiable, gradients flow from
silhouette loss back to the 9 params.

Data was re-padded to CONTENT_SIZE=170 in TARGET_SIZE=256 (black border) to
give the silhouette loss real foreground/background signal.

### Learned Anatomical Parameters

| Parameter | Learned | Default | Range | Notes |
|-----------|---------|---------|-------|-------|
| head_length | **1.101** | 1.00 | 0.85–1.15 | Longer than default |
| head_width | 0.855 | 0.82 | 0.68–0.95 | Slightly wider |
| head_height | **0.721** | 0.62 | 0.50–0.75 | Taller — pushed toward max |
| beak_length | **0.224** | 0.18 | 0.08–0.30 | Snout extension visible |
| beak_hook | 0.043 | 0.04 | 0.01–0.12 | Near default |
| beak_width | 0.505 | 0.50 | 0.35–0.65 | Near default |
| temporal_bulge | 0.054 | 0.05 | 0.00–0.15 | Near default |
| top_flatness | **0.094** | 0.20 | 0.05–0.40 | Rounder crown than expected |

Parameters that moved significantly from defaults: head_length (+10%),
head_height (+16%), beak_length (+24%), top_flatness (−53%). Subtle features
(temporal bulge, beak hook) barely moved — silhouette loss alone doesn't
constrain them well.

### Canonical Shape

The learned shape is a plausible loggerhead head: elongated egg/teardrop with
a subtle snout extension, rounder crown (less flat than anatomical default).
Top-down view shows clear anterior-posterior asymmetry.

![Constrained SDF canonical mesh](artifacts/exploration/canonical_mesh_constrained_50k.png)

### Training Loss Curves

![Training losses](artifacts/training_losses.png)

**Phase structure** (visible in loss curves):

1. **Phase 1 (0–6K)**: Initial shape fitting. Mask loss drops 0.22→0.15,
   logit loss drops 27→0.1 (orientation learned fast). SDF gradient reg
   ramps from 0.
2. **Phase 2 (6K–20K)**: Shape restructuring. Mask loss spikes to 0.40 then
   recovers — the SDF is being reshaped significantly. RGB loss rises from
   0.01→0.06 (more surface area to reconstruct). SDF gradient reg continues
   ramping to ~1.5.
3. **Phase 3 (20K–50K)**: Refinement. Clear discontinuity at 20K —
   deformation reg kicks in, mask loss drops sharply 0.38→0.05, orientation
   target loss drops 2.8→0.4. Losses plateau by ~40K.

**Key loss values at convergence** (iter 50K):

| Loss | Value | Interpretation |
|------|-------|----------------|
| mask_loss | 0.053 | Good silhouette fit |
| rgb_loss | 0.051 | Texture reconstruction (weak) |
| logit_loss | 0.016 | Orientation prediction (strong) |
| logit_loss_target | 0.399 | Viewpoint convergence |
| sdf_bce_reg | 1.442 | SDF boundary sharpness (stable) |
| sdf_gradient_reg | 1.557 | Parameter regularization (stable) |
| deform_reg | 0.006 | Deformation small (constrained SDF) |

### Training Progression (Tensorboard Renders)

Rows: ground truth, RGB prediction, mask GT, mask prediction, albedo, surface
normals. Columns: steps 1K, 5K, 10K, 20K, 30K, 40K, 50K.

![Training progression](artifacts/exploration/constrained_sdf_progression.png)

- **Masks**: Start as small ellipses, grow to match GT by step 20K+
- **Surface normals**: Uniform blobs early, distinct color gradients by 20K+
  (meaningful 3D shape)
- **RGB/Albedo**: Blurry throughout — captures rough color but no scute
  pattern detail. The texture MLP is too smooth for re-ID.

### Pixel Projection Analysis

Bypassed the MLP texture and projected raw image pixels onto the canonical
mesh using the model's predicted pose + nvdiffrast rasterization.

**Scripts**: `scripts/render_and_project.py`, `scripts/single_turtle_multiview.py`,
`scripts/diagnostic_projection.py`

#### Projection Diagnostic

![Diagnostic](artifacts/exploration/constrained_renders/diagnostic_projection.png)

**Pose estimation is accurate**: mesh silhouette overlaps 98.5% of the SAM mask
and 99.3% of mesh pixels fall on foreground. The predicted rotation matrix
confirms correct left/right viewpoint classification.

**Round-trip test passes**: pixels masked by the rasterized mesh reproduce the
input image faithfully — the pixel-to-face mapping is correct.

#### MLP vs Pixel Texture

![MLP vs Pixel](artifacts/exploration/constrained_renders/mlp_vs_pixel_comparison.png)

- **MLP texture**: smooth, washed-out, no scute detail — inherent limitation
  of CoordMLP (maps 3D position → color via neural network)
- **Pixel texture**: scute patterns clearly visible from the same viewpoint

#### Multi-View Re-Rendering

![Multiview](artifacts/exploration/constrained_renders/single_turtle_multiview.png)

Pixel-textured mesh re-rendered from 8 viewpoints. Only the camera-facing
side has texture; the rest is black (no pixels projected there). Visible
texture shows significant distortion compared to the input image.

#### Same-Identity Comparison

![Same identity](artifacts/exploration/constrained_renders/same_identity_comparison.png)

Same turtle (t002) from left and right views. UV textures occupy different
regions of the cylindrical unwrap (as expected). Both show scute patterns
but with distortion.

### Root Cause Analysis: Why Projection Looks Wrong

The pixel projection onto novel views looks distorted despite correct pose
estimation. Three compounding issues identified:

**1. Full ellipsoid geometry is wrong for turtle heads**

The SDF defines a **closed ellipsoid** — a complete egg shape. But a turtle
head photographed from any angle only shows the **front-top quadrant**:
- The **back** transitions into neck/shell and is never visible
- The **bottom** (throat/chin) is occluded in nearly all orientations
- Only ~25% of the mesh surface corresponds to actually photographed geometry

Pixels near silhouette edges get mapped onto surfaces that curve away into
the invisible back/bottom, causing severe stretching.

**2. No meaningful depth variation**

The depth map is nearly flat (camera distance ~10, mesh radius ~1). From
the camera's perspective, the mesh is essentially a flat disc. This means
3D reprojection adds distortion without adding useful parallax information.

**3. Cylindrical UV parameterization doesn't match perspective projection**

The UV mapping (`u = atan2(x,z), v = y_normalized`) distributes texture
uniformly around the ellipsoid, but the camera sees the surface with
perspective foreshortening. Nearby image pixels can map to distant UV
positions near the silhouette, and vice versa.

### Assessment

**What worked:**
- Shape and pose learning converged well (mask + orientation losses)
- The constrained SDF produced a recognizable turtle head shape, not a blob
- Anatomical parameters moved to plausible values
- Phase transitions are clean — the model found structure
- **Pose estimation is accurate** (98.5% mask-SAM overlap)
- Pixel projection pipeline is functional end-to-end

**What didn't work:**
- Texture MLP is too smooth for re-ID (RGB loss plateaued)
- Subtle anatomical features (beak hook, temporal bulge) need more signal
  than silhouette loss alone provides
- **Full ellipsoid wastes ~75% of surface on invisible geometry**
- **3D reprojection adds distortion without useful depth information**
- Cylindrical UV mapping introduces additional warping

### Proposed v4: Half-Dome Geometry

Replace the full ellipsoid SDF with a **half-dome** (hemisphere with back
and ventral cutoffs). Rationale:

- Turtle heads are only visible from the front-top quadrant
- A dome has more uniform curvature than an ellipsoid with 3 separate radii
  → less UV distortion
- Fewer parameters needed: single radius + snout extrusion + beak hook
  (drop head_width/height/length as separate params, temporal_bulge,
  top_flatness — these barely moved from defaults anyway)
- The silhouette edges would correspond to real geometry boundaries
  (where head meets shell/neck) instead of surfaces curving into nowhere
- Simpler UV mapping: hemispherical projection from above, with less
  pole distortion than cylindrical

**Requires retraining** (~8 hours on RTX 6000).

**Alternative**: skip 3D entirely for turtles — use the working pose
estimator for 2D alignment (flip left↔right, coarse rotation), then
compare with DINOv2/MegaDescriptor embeddings. The pose prediction is
the most valuable output of this experiment.

### Next Steps

- [ ] Implement half-dome SDF (fewer params, open back/bottom)
- [ ] Retrain with half-dome geometry (~8h)
- [ ] Evaluate: does half-dome UV projection look correct?
- [ ] Compare: 3D UV re-ID vs 2D pose-aligned embedding re-ID
- [ ] Decision: which approach for competition submission?
