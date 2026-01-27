# Reference: Learning the 3D Fauna of the Web (3D-Fauna)

**Source**: https://arxiv.org/abs/2401.02400
**Date Captured**: 2026-01-26
**Type**: paper

## Summary

This paper presents a pan-category deformable 3D animal model trained on 100+ quadruped species using only 2D Internet images. The key innovation is the Semantic Bank of Skinned Models (SBSM), which uses DINO features to query a learned memory bank that produces adaptive base shapes without requiring species labels. The model reconstructs articulated, textured 3D meshes from single images in a feed-forward pass (seconds vs minutes for optimization methods).

## Key Points

- Unified model for 100+ quadruped species without per-category training
- Semantic Bank mechanism uses DINO features to interpolate between learned shape bases
- Feed-forward inference produces articulated 3D mesh in seconds
- Trained on 78K images from Internet with only 2D supervision (masks, images)
- Outperforms prior work: 0.539 PCK on PASCAL horses vs 0.429 for MagicPony
- Handles rare species with <100 training images effectively

## Relevant Sections

### Pipeline Overview

```
Input Image → DINO-ViT Features → Query Semantic Bank → Base Shape
                                                           ↓
                                         Instance Deformation Network
                                                           ↓
                                         Articulation (Bone Rotations)
                                                           ↓
                                         Textured 3D Mesh + Pose
```

### Core Architecture: Semantic Bank of Skinned Models (SBSM)

The architecture combines three elements:

**1. Skinned Model Foundation (SMPL-style)**
- Base shape: shared across semantically similar animals
- Instance deformation: per-image vertex displacements
- Skeletal articulation: learned bone rotations via linear blend skinning

**2. Semantic Bank Mechanism**
- Memory bank with K=60 key-value pairs storing learned embeddings
- Given image features φ from DINO-ViT, queries bank via attention:

```
w_k = cossim(φ, φ_k^key) / Σ cossim(φ, φ_j^key)
```

- Produces adaptive base shapes reflecting semantic animal similarities
- No manual categorization required - self-discovers shape bases

**3. Multi-Stage Representation**
- Base shape: coordinate MLP using SDF-mesh hybrid
- Instance deformation: per-vertex displacement network
- Articulation: linear blend skinning with learned bone rotations
- Appearance: Lambertian illumination with albedo field

### Training Pipeline

**Three-stage schedule:**

| Stage | Iterations | Components Enabled | Notes |
|-------|------------|-------------------|-------|
| 1 | 0-20k | Base shapes, viewpoint | No articulation for stability |
| 2 | 20k+ | Articulation, mask discriminator | Prevents viewpoint collapse |
| 3 | Later | Instance deformation | Discriminator disabled |

### Loss Functions

**Reconstruction Losses:**
```
ℒ_m = ||M̂ − M||₂² + λ_dt||M̂ ⊙ dt(M)||₁   (mask matching)
ℒ_im = ||M̃ ⊙ (Î − I)||₁                    (RGB reconstruction)
ℒ_feat = DINO feature matching              (PCA-reduced features)
```

**Adversarial Component:**
- Mask discriminator enforces realistic silhouettes from random viewpoints
- Conditioned on base shape embeddings (per-animal-type guidance)
- Addresses photographer bias in Internet data (frontal view preference)

**Total Objective:**
```
ℒ = ℒ_rec + λ_hyp·ℒ_hyp + λ_adv·ℒ_adv + ℛ
```
where ℛ includes Eikonal, deformation, and articulation regularizers.

### Dataset: Fauna

- **Total**: 78,168 images across 128 quadruped species
- **Sources**:
  - Existing datasets (Animals-with-Attributes, APT-36K, Animal3D, DOVE): 8,378 images, ~70 species
  - Internet collection: 69,790 additional images including video frames
- **Split**: 116 categories training, 5 held-out novel categories for testing
- **Preprocessing**: Manual quality curation + automatic segmentation

### Experimental Results

**Keypoint Accuracy (PCK@0.1):**

| Dataset | 3D-Fauna | MagicPony | A-CSM | UMR |
|---------|----------|-----------|-------|-----|
| PASCAL (Horses) | **0.539** | 0.429 | 0.329 | 0.284 |
| APT-36K | **0.782** | - | - | - |
| Animal3D | **0.841** | 0.756 | - | - |

**Per-Category (APT-36K):**
- Horse: 0.853 vs MagicPony 0.775
- Cow: 0.876 vs 0.769
- Zebra: 0.840 vs 0.778
- Giraffe: 0.796 vs 0.699

### Ablation Studies

**Semantic Bank Size (K):**
| K | PCK@0.1 |
|---|---------|
| 2 | 0.724 |
| 60 | 0.782 (chosen) |
| 500 | 0.789 (diminishing returns) |

**Component Ablations:**
- Without SBSM: 0.402 PCK (severe overfitting)
- Category-conditioned: 0.822 (suboptimal on rare species)
- Without discriminator: 0.831 (viewpoint collapse)
- Full model: 0.853

### Technical Details

- **Hybrid SDF-mesh representation** with layer weight modulation
- **Adaptive bone topology** adjusting for diverse body proportions
- **Transformer-based bone rotation prediction** with spatial features
- **Bilateral symmetry enforcement** on base and instance deformations
- **Multi-hypothesis viewpoint prediction** to handle ambiguity

### Limitations

- Restricted to quadrupeds (shared skeletal structure) - excludes bipeds, birds, multi-limbed
- Struggles with highly deformable animals (cats, squirrels)
- Left-right leg confusion in side-view images (symmetry ambiguity)
- Requires light dataset curation and off-the-shelf segmentation
- Test-time texture refinement needed (~50 iterations, <10 seconds)

## Connections

- **Related concepts**: [docs/concepts/canonical-animal-representation.md](../../concepts/canonical-animal-representation.md) - core paper for 3D animal reconstruction approach
- **Related tools**:
  - Uses DINO-ViT features (we use DINOv2)
  - SMPL-style skinned model representation
- **Informs experiments**:
  - Could provide 3D meshes for UV unwrapping (combine with pelage pattern paper)
  - Semantic bank approach could inspire species-adaptive feature extraction
  - Pose estimation as auxiliary signal for re-ID

## Raw Notes

**Authors**: Zizhang Li, Dor Litvak, Ruining Li, Yunzhi Zhang, Tomas Jakab, Christian Rupprecht, Shangzhe Wu, Andrea Vedaldi, Jiajun Wu (Stanford, UT Austin, Oxford)

**Key Dependencies**:
- DINO-ViT for image features
- Off-the-shelf segmentation models
- Differentiable rendering

**Why This Matters for AnimalCLEF**:

1. **Canonical Representation**: The SBSM produces a canonical 3D mesh that normalizes pose - exactly what we need for pose-invariant re-ID

2. **No 3D Supervision**: Trained purely on 2D images with masks - we have these for AnimalCLEF

3. **Semantic Bank**: The learned shape interpolation could help with species that look similar (e.g., different seal species)

4. **Feed-Forward**: Fast inference means practical for large-scale re-ID pipelines

**Potential Integration**:
1. Use 3D-Fauna to get canonical mesh + pose per image
2. Extract UV-mapped texture from mesh (combine with pelage unwrapping)
3. Match in canonical texture space

**Limitations for Our Use**:
- Only quadrupeds - won't work for birds in AnimalCLEF
- May struggle with marine mammals (seals) due to different body plan
- Need to check if pretrained model handles our species

**Questions**:
- Is there a pretrained model available?
- How well does it generalize to seals/sea lions?
- Can we fine-tune on AnimalCLEF species?
- How to handle bird species that this won't cover?
