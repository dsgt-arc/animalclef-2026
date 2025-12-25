# Concept: Learned Canonical Animal Shapes from Images

**Status**: nascent
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

Instead of manually creating or purchasing 3D animal meshes for UV mapping, we can **learn canonical shape representations directly from multi-pose image/video collections**. Recent methods like 3D-Fauna, BANMo, and Canonical Fields demonstrate that category-level 3D models can be self-supervised from 2D observations alone. For animal re-ID, this enables: (1) automatic canonical mesh generation for any species, (2) pose-invariant texture extraction via learned deformation fields, and (3) dense correspondences for CSE-style embedding without manual annotation.

The core insight: if we can learn a deformation field that maps observed poses → canonical pose, we get UV mapping "for free" as the inverse mapping.

## Motivation

**Current limitations:**
- SMAL trained on 41 toy figurines—doesn't cover seals, turtles, salamanders
- DensePose requires manual mesh alignment for each new species
- Purchasing/creating 3D models is expensive and doesn't scale

**What we want:**
```
Many images of species X in different poses
              ↓
    [Self-supervised learning]
              ↓
Canonical 3D shape + deformation model
              ↓
    Any new image → UV texture map
```

**Why this matters for AnimalCLEF:**
- Works for ANY species without manual 3D modeling
- Learned canonical space may better capture species-specific deformations
- Could unify treatment across lynx, turtle, salamander

## Background

### Parametric Models (Traditional)

**SMAL** (Skinned Multi-Animal Linear):
- Learned from 41 toy animal scans
- Covers: lions, cats, dogs, horses, cows, foxes, deer, zebras, hippos
- Shape space generalizes to unseen quadrupeds
- Limitation: Fixed skeleton topology, no aquatic/amphibian support

**SMPL** (humans) → inspires animal models but animals "less cooperative" for scanning

### Neural Implicit Approaches

**BANMo** (CVPR 2022):
- Builds animatable 3D models from casual videos
- Learns: canonical NeRF + neural blend skinning + articulated bones
- Key: Dense correspondences via cycle consistency (self-supervised)
- Tested on humans, cats, dogs

**MoDA**:
- Canonical NeRF + deformation model
- Neural dual quaternion blend skinning (handles large motions)
- Observation space ↔ canonical space transformations

**3D-Fauna** (CVPR 2024):
- **100+ species** from 2D web images only
- SBSM: Semantic Bank of Skinned Models
  - Learns K base shapes automatically
  - Each image → linear combination of bases
  - Uses DINO features for semantic grouping
- Single image → articulated 3D mesh in seconds

### Self-Supervised Canonical Learning

**Canonical Fields** (CVPR 2023):
- Self-supervised pose canonicalization of NeRFs
- Inter-instance consistency loss aligns different instances
- No pre-canonicalized data needed

**Implicit Shape with Dense Correspondence** (ICCV 2023):
- Learns canonical shape + interpolation + dense correspondence
- Fully self-supervised, no skeleton/skinning priors
- Handles large deformations (humans, animals)

## Open Questions

- Can we train species-specific canonical models from AnimalCLEF training data?
- How much data (images/individuals) is needed per species?
- Does a single "quadruped" canonical space work for lynx, or need feline-specific?
- Can 3D-Fauna's pre-trained model be used directly for lynx/salamander?
- How to handle non-quadrupeds (turtles, salamanders)?
- What's the inference cost? Can this run at competition scale?

## Testable Hypotheses

1. **3D-Fauna zero-shot**: Pre-trained 3D-Fauna can extract canonical UV maps for lynx images without fine-tuning, enabling pose-invariant matching

2. **Species-specific beats generic**: A canonical model fine-tuned on lynx images will produce better UV maps than a generic quadruped model

3. **Video bootstrapping**: Training on video sequences (temporal consistency) produces better canonical spaces than training on unordered image collections

4. **Minimal data**: Canonical space can be learned from as few as 50-100 images per species if combined with pre-trained priors (3D-Fauna, DINO)

5. **Laplacian smoothness**: Enforcing Laplacian smoothness on the canonical mesh improves correspondence quality for feature matching

## Connections

- **Based on**:
  - [docs/references/literature/2025-12-24-densepose-animal-applications.md](../references/literature/2025-12-24-densepose-animal-applications.md)
  - [3D-Fauna (CVPR 2024)](https://arxiv.org/abs/2401.02400)
  - [BANMo (CVPR 2022)](https://arxiv.org/abs/2112.12761)
  - [Canonical Fields (CVPR 2023)](https://arxiv.org/abs/2212.02493)
- **Related to**:
  - [docs/concepts/uv-unwrapping-deformable-animals.md](uv-unwrapping-deformable-animals.md)
  - [docs/concepts/local-feature-matching-for-wildlife.md](local-feature-matching-for-wildlife.md)
  - [docs/concepts/training-canonical-animal-models.md](training-canonical-animal-models.md)
- **Could lead to**: Experiments with 3D-Fauna on lynx, self-supervised canonical learning

## Notes

### The Pipeline You're Describing

```
┌─────────────────────────────────────────────────────────────┐
│  TRAINING (per species, once)                               │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Many images        Self-supervised        Canonical       │
│   different poses →  optimization     →     3D model +      │
│   (from web/dataset)  (NeRF, SDF, etc.)    deformation      │
│                                             field           │
│                                                             │
│   Losses:                                                   │
│   - Photometric reconstruction                              │
│   - Cycle consistency (image ↔ canonical ↔ image)          │
│   - Laplacian smoothness on mesh                           │
│   - Semantic consistency (DINO features)                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  INFERENCE (per query image)                                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Query image → Estimate pose → Deform to canonical →       │
│                                                             │
│   → Extract UV texture → Feature matching (LightGlue)       │
│                                                             │
│   OR: Use canonical embeddings directly (CSE-style)         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 3D-Fauna's SBSM Architecture (Detailed)

The Semantic Bank of Skinned Models uses a **key-value memory bank** where shapes aren't stored explicitly—instead, learned embeddings get combined via attention:

```
Memory Bank: K=60 key-value pairs
├── Keys: (K, 384) — DINO-ViT feature dimension
└── Values: (K, 128) — shape latent embedding dimension
```

**Query mechanism:**
```
Image → DINO features (384-dim) → cosine similarity with keys → top-10 attention
                                                                      ↓
                                              Weighted sum of values → shape embedding (128-dim)
                                                                      ↓
                                              Shape decoder MLP → SDF → mesh vertices
```

```python
# Actual SBSM implementation (from paper details)
class SBSM(nn.Module):
    def __init__(self, K=60, key_dim=384, val_dim=128):
        super().__init__()
        # These are LEARNED parameters, not fixed shapes
        self.keys = nn.Parameter(torch.randn(K, key_dim))
        self.values = nn.Parameter(torch.randn(K, val_dim))

    def forward(self, image_features):
        # image_features: (B, 384) from DINO-ViT

        # Compute cosine similarity to all keys
        sim = F.cosine_similarity(
            image_features.unsqueeze(1),  # (B, 1, 384)
            self.keys.unsqueeze(0),        # (1, K, 384)
            dim=-1
        )  # → (B, K)

        # Top-k selection (k=10 in practice)
        topk_sim, topk_idx = sim.topk(10, dim=-1)
        weights = F.softmax(topk_sim, dim=-1)  # (B, 10)

        # Weighted combination of selected values
        selected_values = self.values[topk_idx]  # (B, 10, 128)
        shape_embedding = (weights.unsqueeze(-1) * selected_values).sum(dim=1)

        return shape_embedding  # → (B, 128) → feeds into shape decoder

# Shape decoder: embedding → SDF field → marching cubes → mesh
# Also predicts: skinning weights, bone rotations
```

**Key insight**: Similar animals cluster via DINO similarity:
- Zebra ↔ Horse: 0.42 cosine similarity
- Zebra ↔ Arctic fox: 0.06 cosine similarity

**To add new species**, don't manually add shapes—fine-tune the bank:
1. Add images of new species to training data
2. Keys/values will adapt to accommodate new shapes
3. Or increase K (e.g., K=80) and retrain for more capacity

### Laplacian Regularization

The user mentioned Laplacian—this is key for mesh smoothness:

```python
def laplacian_loss(vertices, faces):
    """
    Encourages smooth canonical mesh by penalizing
    deviation from local neighborhood average.

    L = Σ_i ||v_i - mean(neighbors(v_i))||²
    """
    L = compute_laplacian_matrix(faces)
    return (L @ vertices).pow(2).sum()
```

This prevents the learned canonical shape from having spurious high-frequency artifacts.

### Species-Specific Considerations

| Species | Topology | Existing Models | Approach |
|---------|----------|-----------------|----------|
| Lynx | Quadruped | SMAL (cat-like), 3D-Fauna | Fine-tune 3D-Fauna |
| Sea turtle | Rigid shell + flippers | None standard | May not need—shell is rigid |
| Salamander | Elongated, 4 limbs | None | Train from scratch or use generic deformable |

### Potential Quick Win

**3D-Fauna is already trained on 100+ species:**
1. Check if lynx (or close feline) is included
2. If yes: Use directly for canonical extraction
3. If no: Fine-tune on lynx images

```bash
# Hypothetical usage
python infer.py --image lynx.jpg --output canonical_mesh.obj
# → Get canonical 3D mesh + UV coordinates
```

### Resources

- **3D-Fauna**: https://kyleleey.github.io/3DFauna/
- **BANMo**: https://banmo-www.github.io/
- **SMAL**: https://smal.is.tue.mpg.de/
- **SMALify** (fitting SMAL to images): https://github.com/benjiebob/SMALify
- **Canonical Fields**: https://ivl.cs.brown.edu/research/canonical-fields.html
