# Reference: Unsupervised Pelage Pattern Unwrapping for Animal Re-identification

**Source**: https://arxiv.org/abs/2506.15369
**Date Captured**: 2026-01-26
**Type**: paper

## Summary

This paper addresses the challenge of identifying individual animals when their distinctive fur or skin patterns deform due to body movement and posture changes. The authors develop a geometry-aware texture mapping technique that uses surface normal estimation to normalize patterns into a standardized 2D canonical UV space, trained in a self-supervised manner without ground truth UV annotations.

## Key Points

- Pattern unwrapping uses surface normal estimation to convert 3D fur patterns into 2D canonical UV space while maintaining geometric consistency
- Self-supervised training requires no ground truth UV annotations
- Demonstrates up to 5.4% improvement in re-identification accuracy across diverse poses and viewing angles
- Validated on Saimaa ringed seals and leopards featuring highly deformable fur patterns
- Integrates with existing re-identification techniques as a preprocessing step

## Relevant Sections

### Pipeline Overview

The framework consists of three main components:

1. **Instance Segmentation** - Isolate the animal from background
2. **Surface Normal Estimation** - Capture 3D geometry from 2D image
3. **Geometry-Aware UV Mapping** - Project pattern to canonical 2D space
4. **Pattern Matching** - Re-ID in unwrapped texture space

```
Input Image → Segmentation (SEEM) → Normal Estimation (Metric3Dv2) → UV Mapping Network → Unwrapped Texture → Feature Matching
```

### Instance Segmentation

Uses SEEM (Segment Everything Everywhere Model) for promptable, interactive segmentation to isolate the animal and exclude irrelevant background.

### Surface Normal Estimation

Employs **Metric3Dv2** for monocular depth and normal estimation from natural images. Key detail: normals are estimated on the **original unsegmented image** to preserve environmental context that aids geometry estimation.

### Geometry-Aware UV Mapping

The mapping function is defined as:

```
g: (x, y) ↦ (u, v)
```

where (x,y) are pixel coordinates and (u,v) are UV coordinates.

The approach adapts Jafarian et al.'s method with an important modification: **partial derivatives clipping** to better handle singularities (e.g., sharp changes in gradient direction at body part boundaries).

The UV mapping is constrained to preserve **isometry** between the 3D surface and 2D texture space - distances on the animal's surface should map to equivalent distances in UV space.

### Neural Network Architecture

The UV mapping network consists of:
- Fourier positional encoding layer (helps network learn high-frequency details)
- Six dense layers with ReLU activation (reduced from original architecture for efficiency)
- Multi-layer perceptron framework

### Texture Unwrapping Process

1. Collect pixels with their corresponding UV coordinates from the mapping network
2. Apply **Delaunay triangulation** to create mesh subdivision in UV space
3. Interpolate color values using **barycentric coordinates** within triangles
4. Output: rectangular unwrapped texture image

### Training Procedure

- **Schedule**: 100 epochs pretraining + 300 epochs main training
- **Learning rate**: 10⁻⁵ initial, cosine annealing scheduler
- **Loss function**: Encodes isometry constraints (surface distances preserved in UV space)
- **Self-supervised**: No ground truth UV annotations required

### Experimental Results

#### SealID Dataset (Saimaa Ringed Seals)
- 480 annotations, 146 individuals
- Consistent improvements across all feature descriptors
- **Best result**: DISK method improved from 12.7% → 15.4% mAP (**+5.4% Top-1 accuracy**)
- LightGlue+DogHardNet: ~2-3% improvement

#### Leopard Dataset
- 938 annotations, 256 individuals
- Mixed results - only LightGlue+DogHardNet showed improvement (~1-2%)
- Performance depends heavily on normal estimation quality
- Leopard poses/lighting may challenge normal estimation more than seals

### Key Qualitative Finding

The unwrapping process successfully "removed the crease around the front paw and produced stronger matches in that region" - demonstrating that geometric normalization enables higher-confidence feature matching despite pose variation.

### Limitations Noted

- Performance dependent on quality of surface normal estimation
- May struggle with extreme poses or occlusions
- Leopard results suggest method works better for some species/viewpoints than others

## Connections

- **Related concepts**: [docs/concepts/canonical-animal-representation.md](../../concepts/canonical-animal-representation.md) - directly implements UV mapping for canonical representations without 3D supervision
- **Related tools**: Uses Metric3Dv2 (already in vendor/Metric3D) for surface normal estimation
- **Informs experiments**:
  - Pattern normalization for AnimalCLEF species with distinctive markings (seals, big cats)
  - Could combine with DINOv2 features instead of local feature matchers
  - Useful for species where pose variation is a major challenge

## Raw Notes

**Authors**: Aleksandr Algasov, Ekaterina Nepovinnykh, Fedor Zolotarev, Tuomas Eerola, Heikki Kälviäinen, Pavel Zemčík, Charles V. Stewart

**Key Dependencies**:
- SEEM for segmentation
- Metric3Dv2 for surface normals (we have this in vendor/)
- Local feature matchers: DISK, SuperPoint, LightGlue, DogHardNet

**Relevance to AnimalCLEF 2026**:
This is directly aligned with the canonical animal representation approach. Key advantages:
1. Self-supervised - no need for UV ground truth annotations
2. Works with monocular images - no multi-view or 3D data required
3. Species-agnostic in principle (though results vary)
4. Can be combined with any downstream re-ID method

**Potential Integration Path**:
1. Use Metric3D (already have) for normal estimation
2. Train UV mapping network per-species or unified
3. Apply unwrapping as preprocessing before feature extraction
4. Could enhance both local matching (LightGlue) and global features (DINOv2)

**Questions to Investigate**:
- How well does this generalize to bird species (feathers vs fur)?
- Can we use predicted normals from 3DAnimals model instead of Metric3D?
- What's the computational overhead at inference time?
