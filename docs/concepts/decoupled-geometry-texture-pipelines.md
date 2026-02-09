# Concept: Decoupled Geometry and Texture Pipelines

**Status**: developing
**Created**: 2026-02-09
**Updated**: 2026-02-09

## Idea

Use two separate pipelines for 3D animal re-identification: one for **geometry
estimation** (canonical mesh, pose, articulation) and another for **high-resolution
texture capture** (real pelage detail). The geometry pipeline provides a shared
canonical space across all images; the texture pipeline captures the actual
high-frequency appearance that distinguishes individuals.

Fauna's learned MLP texture is smooth and "blobby" — it captures coarse color
distributions but loses the fine spot/stripe patterns that are discriminative for
re-ID. By decoupling geometry from texture, we can use Fauna's strong shape prior
while replacing its texture with real pixel observations or a higher-fidelity
representation like 3D Gaussian Splatting.

## Motivation

In experiment 002 (lynx texture stitching), we observed that:

- **Fauna's MLP textures** produce complete but low-frequency UV maps. The neural
  texture network smooths away the fine-grained pelage patterns (spots, rosettes)
  that distinguish individual lynxes.
- **Real pixel projection** (hybrid UV mode) captures high-frequency detail but
  only covers ~5-6% of the UV surface per image. Even with 45 views, union
  coverage reaches ~68% with structural gaps.
- **The bottleneck is texture, not geometry.** Fauna's pose estimation and mesh
  reconstruction are good enough — the canonical shape is consistent across views.
  What's missing is getting real appearance detail into the canonical space.

This motivates separating the two concerns: let Fauna handle the hard problem
(articulated 3D reconstruction from a single image) and use a different method
for the easy-but-important problem (preserving high-frequency texture).

## Background

### Current Pipeline (Experiment 002)

```
Image → Fauna → {Mesh, Pose, MLP Texture} → Cylindrical UV Projection → Composite
```

Three UV extraction modes implemented:
- **Sparse**: Real pixels scattered via DMTet atlas (fragmented, ~1.6% coverage)
- **Dense**: MLP texture sampled via cylindrical projection (100% coverage, blobby)
- **Hybrid**: Real pixels in cylindrical UV + MLP fallback (5-6% real, rest MLP)

### 3D Gaussian Splatting (3DGS)

3DGS represents scenes as millions of colored 3D Gaussians. Relevant properties:

| Property | 3DGS | Fauna Mesh |
|----------|------|------------|
| Texture fidelity | Photorealistic | Blobby MLP |
| Surface/UV parameterization | None (point cloud) | Yes (DMTet/cylindrical) |
| Per-scene optimization | Minutes per image | Feed-forward (~1 sec) |
| Animal shape prior | None | Learned across 128 species |
| Canonical space | Per-scene only | Shared across all images |

**Key insight**: 3DGS excels at texture but lacks a canonical surface;
Fauna excels at canonical geometry but has poor texture. A hybrid could
combine both strengths.

### SuGaR / 2DGS

Newer methods that extract triangle meshes from Gaussian splat reconstructions:
- **SuGaR**: Regularizes 3DGS to align splats with surfaces, then extracts mesh
- **2DGS**: Uses 2D Gaussian primitives (flat disks) that naturally define surfaces

These could provide both photorealistic texture AND a surface to unwrap, bridging
the gap between splats and meshes.

### EKF for Multi-View Fusion

For combining texture observations across views, an Extended Kalman Filter could
maintain per-UV-pixel state estimates with principled uncertainty:

- **State**: (R, G, B) color per UV pixel + covariance matrix
- **Measurements**: Each image provides observations with noise proportional to:
  - Pose estimation uncertainty
  - Viewing angle (grazing angles → more error)
  - Distance from silhouette boundary (edge pixels → mesh misalignment)
  - Number of screen pixels mapping to each UV bin
- **Benefit over naive averaging**: Automatic outlier downweighting (a single green
  background pixel against 4 brown observations gets suppressed), plus an
  uncertainty map showing which UV regions are well-estimated

Since the texture is static (the animal's pattern doesn't change between photos),
this simplifies to a linear Kalman filter — mathematically a weighted average with
principled weights derived from measurement noise models.

- [3D-Fauna](../references/literature/2026-01-26-3d-fauna-learning-3d-animals.md)
- [Unsupervised Pelage Pattern Unwrapping](../references/literature/2026-01-26-unsupervised-pelage-pattern-unwrapping.md)
- [Normal-guided Garment UV](../references/literature/2026-01-30-normal-guided-garment-uv.md)

## Open Questions

- Can 3DGS be initialized from Fauna's mesh to speed convergence and inherit the
  canonical parameterization?
- How many views are needed for SuGaR/2DGS to produce a usable mesh for a single
  individual from camera trap data?
- Is the EKF fusion approach worth the complexity over simpler confidence-weighted
  averaging, given that segmentation masking would eliminate most outliers?
- Could a per-individual fine-tuned texture network (starting from Fauna's MLP)
  capture high-frequency detail without needing 3DGS at all?
- What is the minimum angular diversity needed for adequate texture coverage?
  (Current data: 68% from 45 images with limited viewpoint diversity)

## Testable Hypotheses

1. **Hybrid UV with segmentation masking** produces composite textures that improve
   re-ID mAP over raw image baselines (DISK + LightGlue evaluation).
2. **3DGS initialized from Fauna's mesh** converges faster and produces better
   texture than 3DGS from scratch, measured by PSNR on held-out views.
3. **EKF fusion** produces sharper composite textures (higher Laplacian variance)
   than mean/median blending, with fewer background artifacts.
4. **Coverage scales sublinearly** with view count — 10 diverse-angle images
   achieve >80% of the coverage from 45 same-angle images.

## Connections

- **Based on**: [canonical-representations-for-animal-reid](canonical-representations-for-animal-reid.md), [3D-Fauna](../references/literature/2026-01-26-3d-fauna-learning-3d-animals.md)
- **Related to**: [uv-unwrapping-deformable-animals](uv-unwrapping-deformable-animals.md), [sam3-masking-animalclef](sam3-masking-animalclef.md)
- **Could lead to**: Experiment 003 (3DGS texture capture), EKF-based texture fusion pipeline

## Notes

### Coverage Analysis (Experiment 002, lynx_006)

- 45 camera trap images → 68.3% UV coverage (still climbing, not plateaued)
- Torso/body (v=192-384): 90-95% covered
- Head (v=0-64) and feet (v=448-512): 33-47% — geometrically thin extremities
- Two weak angular bands (u=192-320): ~44% — consistent camera trap bias
- Per-image hybrid visibility: 5.4-5.8% (~14K real pixels per image)

### Practical Priority Order

1. **Segmentation masking** (SAM3) — eliminates background contamination, the
   single biggest quality issue. Green vegetation is being projected onto meshes.
2. **Confidence-weighted fusion** — weight pixels by viewing angle + boundary
   distance. Approximates EKF without full machinery.
3. **Full EKF fusion** — if 1+2 aren't sufficient for clean composites.
4. **3DGS/SuGaR exploration** — for cases where MLP fill regions need
   photorealistic quality (e.g., the 32% structural gaps).

### Why Not Just 3DGS End-to-End?

3DGS alone doesn't work for this use case because:
- No shared canonical space across images (each reconstruction is independent)
- No animal shape prior (Fauna's SBSM gives consistent meshes across species)
- Per-image optimization is slow (~minutes vs. Fauna's ~1 second feed-forward)
- No UV parameterization for texture stitching

The value of the decoupled approach is keeping Fauna's canonical geometry while
upgrading only the texture representation.
