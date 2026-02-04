# Concept: UV Unwrapping for Deformable Animal Re-ID

**Status**: nascent
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

Animals with highly deformable bodies (seals, big cats, primates) present a fundamental challenge: the same pelage pattern appears geometrically different across poses. UV unwrapping addresses this by mapping the animal's 3D surface to a canonical 2D texture space, creating a pose-invariant representation. Recent work (June 2025) demonstrates **+5.4% re-ID accuracy** on seals and leopards using self-supervised UV coordinate estimation—no ground truth annotations required.

This approach transforms the problem from "match deformed patterns" to "match normalized textures," enabling standard feature matching methods to work more effectively.

## Motivation

**Why this matters for AnimalCLEF:**
- AnimalCLEF 2025 includes **Eurasian lynxes** (highly deformable felines)
- Seals/sea mammals may appear in future editions
- Addresses a core failure mode of global descriptors on flexible species

**The deformation problem:**
```
Same Individual, Different Poses:

  Pose A              Pose B              Pose C
  ┌─────┐            ┌───────┐           ┌──┐
  │●  ● │            │ ●   ● │           │● │
  │ ●●  │   ≠        │●●     │    ≠      │●●│
  │●   ●│            │  ●  ● │           │● │
  └─────┘            └───────┘           └──┘

  After UV Unwrapping → All map to same canonical texture
```

**Key insight:** Body pose changes the *geometry* but not the *identity*. UV mapping factors out geometry.

## Background

### DensePose Foundation

DensePose (Facebook Research) established the approach for humans:
- Maps every pixel to a point on a 3D body surface mesh
- Creates UV coordinates (u, v) for each visible pixel
- Enables texture transfer and pose-invariant representations

DensePose 3D extended this to articulated objects including animals, learning without 3D scans using only 2D annotations.

### Transfer to Animals

"Transferring Dense Pose to Proximal Animal Classes" (CVPR 2020):
- Created DensePose-Chimps dataset with compatible UV mapping to humans
- Challenge: Despite shared topology, body proportions differ significantly
- Approach: Carefully designed canonical mapping for cross-species compatibility

### Pelage Pattern Unwrapping (June 2025)

Most directly relevant recent work:
- **Self-supervised**: No ground truth UV annotations needed
- **Surface normal estimation**: Guides unwrapping while preserving geometric consistency
- **Species tested**: Saimaa ringed seals, leopards
- **Result**: Up to 5.4% improvement in re-ID accuracy

Pipeline:
```
Image → Surface Normal Estimation → UV Coordinate Prediction → Unwrapped Texture → Feature Matching
```

- [LightGlue & SuperPoint Reference](docs/references/literature/2025-12-24-lightglue-superpoint-local-features.md)
- [DensePose and Animal Applications](docs/references/literature/2025-12-24-densepose-animal-applications.md)
- [Local Feature Matching for Wildlife](docs/concepts/local-feature-matching-for-wildlife.md)

## Open Questions

- How well does self-supervised UV estimation generalize across species?
- What's the minimum training data needed for a new species?
- Can we use a generic animal mesh (like SMAL) or need species-specific templates?
- How does UV quality degrade with occlusion?
- Is there a lightweight version suitable for inference-time preprocessing?
- Can synthetic 3D animal models provide pre-training signal?

## Testable Hypotheses

1. **Deformable species benefit most**: UV unwrapping will improve lynx re-ID accuracy by >3% but provide minimal benefit for turtles (rigid shells)

2. **Self-supervised suffices**: A model trained self-supervised on target species will match or exceed one trained with ground truth UV annotations

3. **Cross-species transfer**: UV estimation pre-trained on leopards will transfer to lynxes with minimal fine-tuning due to similar feline body structure

4. **Complementary to global features**: Combining UV-unwrapped local matching with MegaDescriptor will outperform either alone

5. **Pose estimation as proxy**: Off-the-shelf animal pose estimators (e.g., DeepLabCut, SuperAnimal) provide sufficient geometric signal to guide approximate unwrapping

## Connections

- **Based on**:
  - [Pelage Pattern Unwrapping (arXiv 2506.15369)](https://arxiv.org/abs/2506.15369)
  - [DensePose 3D (ICCV 2021)](https://arxiv.org/abs/2109.00033)
  - [Transferring Dense Pose to Animals](https://www.robots.ox.ac.uk/~vedaldi/assets/pubs/sanakoyeu20transferring.pdf)
- **Related to**:
  - [docs/concepts/local-feature-matching-for-wildlife.md](local-feature-matching-for-wildlife.md)
  - [docs/concepts/baks-baus-evaluation-metrics.md](baks-baus-evaluation-metrics.md)
  - [docs/concepts/learned-canonical-animal-shapes.md](learned-canonical-animal-shapes.md)
  - [docs/concepts/training-canonical-animal-models.md](training-canonical-animal-models.md)
- **Could lead to**: Experiments on lynx subset, comparison of pose-estimation approaches, 3D-Fauna evaluation

## Notes

### Technical Approach Options

| Approach | Pros | Cons |
|----------|------|------|
| **Full UV estimation** | Most accurate, handles all deformations | Requires training, species-specific |
| **Pose-based warping** | Can use off-the-shelf pose estimators | Approximate, may not handle all body parts |
| **Template mesh fitting** | Explicit 3D model, well-understood | Needs species mesh (SMAL for quadrupeds) |
| **Learned implicit surface** | No explicit template needed | More complex, less interpretable |

### Available Resources

**Pose estimation:**
- DeepLabCut: Multi-animal, customizable keypoints
- SuperAnimal: Foundation model for 45+ species
- SLEAP: Designed for challenging conditions

**3D Animal Models:**
- SMAL (Skinned Multi-Animal Linear): Dogs, horses, cows, hippos, cats
- SMALR: Extended with birds
- Custom meshes may be needed for seals

**DensePose:**
- Part of Detectron2: `detectron2/projects/DensePose`
- Trained on humans, transfer learning needed

### Implementation Considerations

```python
# Conceptual pipeline (not actual code)

class UVUnwrapper:
    def __init__(self, species='lynx'):
        self.surface_estimator = load_surface_normal_net(species)
        self.uv_predictor = load_uv_net(species)

    def unwrap(self, image, mask):
        # 1. Estimate surface normals
        normals = self.surface_estimator(image, mask)

        # 2. Predict UV coordinates per pixel
        uv_coords = self.uv_predictor(image, normals)

        # 3. Sample texture at UV locations
        texture = sample_to_uv_space(image, uv_coords)

        return texture  # Canonical, pose-invariant
```

### Species Priority for AnimalCLEF

| Species | Deformability | UV Benefit Expected |
|---------|---------------|---------------------|
| Eurasian lynx | High | High (feline) |
| Salamander | Medium | Medium |
| Sea turtle | Low (shell) | Low |

### Potential Pre-training Strategy

1. Train on large synthetic dataset (3D animal models with known UV)
2. Fine-tune on real images self-supervised (surface consistency loss)
3. Evaluate on held-out poses

### Related Work to Explore

- "A Horse with no Labels" (CVPR 2023) - Self-supervised horse pose
- "Unsupervised 3D Animal Canonical Pose Estimation" (FG 2023)
- BARC/BITE: Dog body reconstruction from images
