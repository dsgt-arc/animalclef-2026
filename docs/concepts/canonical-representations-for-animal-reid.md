# Concept: Canonical Representations for Pose-Invariant Animal Re-ID

**Status**: nascent
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

Animals with deformable bodies present a fundamental re-identification challenge: the same pelage pattern appears geometrically different across poses. **Canonical representations** address this by mapping observed poses to a standardized space where identity features are consistent regardless of body configuration.

Three main approaches exist:
1. **UV Unwrapping**: Map 3D surface to canonical 2D texture space
2. **Learned Canonical Shapes**: Self-supervised 3D model learning from images/video
3. **Pattern-Based Methods**: Skip 3D entirely for species with distinctive markings

**Key insight**: Body pose changes the *geometry* but not the *identity*. Canonical representations factor out geometry.

## Motivation

**The deformation problem:**
```
Same Individual, Different Poses:

  Pose A              Pose B              Pose C
  ┌─────┐            ┌───────┐           ┌──┐
  │●  ● │            │ ●   ● │           │● │
  │ ●●  │   ≠        │●●    │    ≠      │●●│
  │●   ●│            │  ●  ●│           │● │
  └─────┘            └───────┘           └──┘

  After Canonical Mapping → All map to same representation
```

**Why this matters for AnimalCLEF:**
- Eurasian lynx: Highly deformable felines where pose variation breaks global descriptors
- Sea turtle: Rigid shell means simpler approaches may suffice
- Salamander: Distinctive patterns make 3D unnecessary—pattern-based methods achieve 95-99%+

**Current limitations of manual approaches:**
- SMAL trained on 41 toy figurines—doesn't cover seals, turtles, salamanders
- DensePose requires manual mesh alignment for each new species
- Purchasing/creating 3D models is expensive and doesn't scale

## Background

### Parametric Models (Traditional)

**SMAL** (Skinned Multi-Animal Linear):
- Learned from 41 toy animal scans
- Covers: lions, cats, dogs, horses, cows, foxes, deer, zebras, hippos
- Shape space generalizes to unseen quadrupeds
- Limitation: Fixed skeleton topology, no aquatic/amphibian support

**SMPL** (humans) inspired animal models but animals are "less cooperative" for scanning.

### DensePose Foundation

DensePose (Facebook Research) established UV mapping for humans:
- Maps every pixel to a point on a 3D body surface mesh
- Creates UV coordinates (u, v) for each visible pixel
- Enables texture transfer and pose-invariant representations

DensePose 3D extended this to articulated objects including animals, learning without 3D scans using only 2D annotations.

### Neural Implicit Approaches

**BANMo** (CVPR 2022):
- Builds animatable 3D models from casual videos
- Learns: canonical NeRF + neural blend skinning + articulated bones
- Key: Dense correspondences via cycle consistency (self-supervised)
- Tested on humans, cats, dogs

**3D-Fauna** (CVPR 2024):
- **100+ species** from 2D web images only
- Single image → articulated 3D mesh in seconds
- Uses SBSM (Semantic Bank of Skinned Models) with learned shape bases

**Canonical Fields** (CVPR 2023):
- Self-supervised pose canonicalization of NeRFs
- Inter-instance consistency loss aligns different instances
- No pre-canonicalized data needed

### Pelage Pattern Unwrapping (June 2025)

Most directly relevant recent work for re-ID:
- **Self-supervised**: No ground truth UV annotations needed
- **Surface normal estimation**: Guides unwrapping while preserving geometric consistency
- **Species tested**: Saimaa ringed seals, leopards
- **Result**: Up to **+5.4% improvement** in re-ID accuracy

Pipeline:
```
Image → Surface Normal Estimation → UV Coordinate Prediction → Unwrapped Texture → Feature Matching
```

## Methods

### Method 1: UV Unwrapping

UV unwrapping maps the animal's 3D surface to a canonical 2D texture space, creating a pose-invariant representation.

**Technical Approach Options:**

| Approach | Pros | Cons |
|----------|------|------|
| **Full UV estimation** | Most accurate, handles all deformations | Requires training, species-specific |
| **Pose-based warping** | Can use off-the-shelf pose estimators | Approximate, may not handle all body parts |
| **Template mesh fitting** | Explicit 3D model, well-understood | Needs species mesh (SMAL for quadrupeds) |
| **Learned implicit surface** | No explicit template needed | More complex, less interpretable |

**Conceptual Pipeline:**
```python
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

### Method 2: Learned Canonical Shapes

Learn canonical shape representations directly from multi-pose image/video collections without manual 3D modeling.

**The core insight**: If we can learn a deformation field that maps observed poses → canonical pose, we get UV mapping "for free" as the inverse mapping.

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

#### 3D-Fauna's SBSM Architecture

The Semantic Bank of Skinned Models uses a **key-value memory bank** where shapes are combined via attention:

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
class SBSM(nn.Module):
    def __init__(self, K=60, key_dim=384, val_dim=128):
        super().__init__()
        self.keys = nn.Parameter(torch.randn(K, key_dim))
        self.values = nn.Parameter(torch.randn(K, val_dim))

    def forward(self, image_features):
        # image_features: (B, 384) from DINO-ViT
        sim = F.cosine_similarity(
            image_features.unsqueeze(1),  # (B, 1, 384)
            self.keys.unsqueeze(0),        # (1, K, 384)
            dim=-1
        )  # → (B, K)

        topk_sim, topk_idx = sim.topk(10, dim=-1)
        weights = F.softmax(topk_sim, dim=-1)  # (B, 10)

        selected_values = self.values[topk_idx]  # (B, 10, 128)
        shape_embedding = (weights.unsqueeze(-1) * selected_values).sum(dim=1)

        return shape_embedding  # → (B, 128) → feeds into shape decoder
```

**Key insight**: Similar animals cluster via DINO similarity (Zebra ↔ Horse: 0.42, Zebra ↔ Arctic fox: 0.06).

### Method 3: Pattern-Based (Skip 3D Entirely)

For species with distinctive spot/stripe patterns (salamanders, newts, some turtles), **3D canonical models are unnecessary**. The patterns themselves are unique identifiers.

**Why Pattern-Based Methods Work:**
1. **Patterns are fingerprints**: Belly/dorsal spots are unique and stable over time
2. **SIFT/SURF are pose-invariant**: Keypoint methods handle rotation/scale by design
3. **Decades of validation**: Ecologists have used photo-ID on amphibians since 2000s
4. **High accuracy**: 95-99%+ without any pose normalization

**Available Software for Amphibians:**

| Software | Method | Species | Accuracy |
|----------|--------|---------|----------|
| **I3S Pattern+** | SURF keypoints | Newts, toads, salamanders | 95%+ |
| **Wild-ID** | SIFT keypoints | General amphibians | 99%+ |
| **AmphIdent** | Pattern matching | Fire salamanders, newts | High |
| **HotSpotter** | SIFT + LNBNN | General wildlife | 90%+ |

**Deep Learning Alternative:**
```python
import timm
import albumentations as A

# Heavy augmentation handles pose implicitly
transforms = A.Compose([
    A.RandomRotate90(p=1.0),  # Critical for pose invariance
    A.RandomCrop(height=224, width=224),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    A.Normalize(),
])

# Train as classification or use as feature extractor
model = timm.create_model('tf_efficientnetv2_s',
                          pretrained=True,
                          num_classes=num_individuals)
```

**Key insight**: Rotation augmentation during training handles pose variation—no explicit normalization needed.

## Decision Tree: Which Approach to Use

```
Does species have distinctive spot/stripe patterns?
├── Yes → Use pattern-based methods (I3S, Wild-ID, or deep learning)
│         No 3D needed!
│
└── No/Unclear → Is your species a quadruped?
                 ├── Yes → Is it similar to species in 3D-Fauna?
                 │         ├── Yes → Use pre-trained 3D-Fauna
                 │         └── No → Fine-tune 3D-Fauna
                 └── No → Do you have videos?
                           ├── Yes → Use BANMo
                           └── No → Collect videos or use 2D normalization
```

**When to Use Pattern-Based vs 3D:**

| Criterion | Pattern-Based | 3D Canonical |
|-----------|---------------|--------------|
| Species has spots/stripes | Use this | Overkill |
| Patterns are stable over time | Use this | Not needed |
| Need pose-invariant texture | Maybe | Use this |
| Body is highly deformable | Often sufficient | May help |
| Have videos | Not needed | Enables BANMo |
| Have only images | Works great | 3D-Fauna or pattern |

## Practical Training Guide

### Option A: Use Pre-trained 3D-Fauna (Recommended for Quadrupeds)

**If your species is covered or similar to a covered species:**

```bash
# 1. Download pre-trained model
git clone https://github.com/3DAnimals/3DAnimals
cd 3DAnimals

# 2. Prepare your image (256×256, with mask)

# 3. Run inference
python demo.py --image your_lynx.jpg --output mesh.obj
# Output: Canonical 3D mesh + UV coordinates + articulation
```

**Time**: Seconds per image (inference only)

### Option B: Fine-tune 3D-Fauna on New Species

**If your species is not covered but is a quadruped:**

```python
# 1. Collect images (recommended: 500-1000 per species)
# Sources: iNaturalist, Flickr, video frames

# 2. Generate masks automatically
from segment_anything import SamPredictor

# 3. Extract DINO features
from transformers import ViTModel
dino = ViTModel.from_pretrained('facebook/dino-vits16')
features = dino(images).last_hidden_state

# 4. Fine-tune (1-2 days on A40)
```

**Data Requirements:**
- 500-1000 images per species (more is better)
- Diverse poses and viewpoints
- Clean backgrounds preferred but not required

### Option C: Train BANMo from Scratch (For Novel Body Plans)

**Required for salamanders, seals, or other non-quadrupeds:**

#### Step 1: Collect Videos
```
- 10-15 videos of the species
- Different individuals acceptable (learns shared shape)
- 30-60 seconds each, various poses
- Good lighting, minimal occlusion
```

#### Step 2: Preprocess Videos
```bash
# Extract frames
ffmpeg -i video.mp4 -vf fps=10 frames/%04d.jpg

# Generate masks (use SAM, PointRend, or manual)
python preprocess/run_mask.py --seqname salamander

# Compute optical flow
python preprocess/run_flow.py --seqname salamander
```

#### Step 3: Train
```bash
# Short schedule (4 hours, 2× V100)
bash scripts/template.sh 0,1 salamander 10001 "no" "no"

# Full schedule (12 hours, higher quality)
bash scripts/template-long.sh 0,1 salamander 10001 "no" "no"
```

### Option D: 2D Normalization (Simpler Alternative)

For species where 3D is overkill or impractical:

```python
import cv2
import numpy as np

def preprocess_for_matching(image, mask):
    """Minimal preprocessing for pattern-based matching."""
    # 1. Crop to animal bounding box
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(contours[0])
    cropped = image[y:y+h, x:x+w]
    cropped_mask = mask[y:y+h, x:x+w]

    # 2. Align to principal axis (rough pose normalization)
    moments = cv2.moments(cropped_mask)
    if moments['mu20'] != moments['mu02']:
        angle = 0.5 * np.arctan2(2 * moments['mu11'],
                                  moments['mu20'] - moments['mu02'])
        M = cv2.getRotationMatrix2D((w/2, h/2), np.degrees(angle), 1)
        cropped = cv2.warpAffine(cropped, M, (w, h))

    # 3. Resize to standard size
    return cv2.resize(cropped, (256, 256))
```

## Computational Requirements

| Method | GPU | VRAM | Training Time | Inference |
|--------|-----|------|---------------|-----------|
| 3D-Fauna (pre-trained) | Any | 8GB | 0 | Seconds |
| 3D-Fauna (fine-tune) | A40 | 48GB | 1-5 days | Seconds |
| BANMo (short) | 2× V100 | 32GB | 4 hours | Seconds |
| BANMo (full) | 2× V100 | 32GB | 12 hours | Seconds |
| SMAL fitting | Any | 4GB | 0 | Seconds |
| Pattern-based (I3S) | CPU | - | 0 | Seconds |

## AnimalCLEF Species Recommendations

| Species | Body Type | Deformability | Recommended Approach |
|---------|-----------|---------------|----------------------|
| Eurasian lynx | Quadruped | High | 3D-Fauna (may already cover felines) |
| Sea turtle | Rigid shell + flippers | Low | Pattern-based (shell patterns are stable) |
| Salamander | Elongated, distinctive patterns | Medium | **Pattern-based** (I3S, Wild-ID, or deep learning) |

**Salamander-Specific:**
1. Use belly patterns (most distinctive, well-studied)
2. I3S Pattern+ for quick start (no training, works immediately)
3. EfficientNet for scale (train on your dataset for 99%+ accuracy)
4. Heavy rotation augmentation handles pose without explicit normalization

**Accuracy Benchmarks from Literature:**

| Study | Species | Method | Accuracy |
|-------|---------|--------|----------|
| Takaya et al. 2023 | Japanese giant salamander | EfficientNetV2 | 99.86% |
| Mettouris et al. 2016 | Alpine/smooth newts | Wild-ID | 99%+ |
| Gamble et al. 2008 | Marbled salamander | Custom SIFT | 95% in top 10 |

## Open Questions

- Can 3D-Fauna generalize to lynx without fine-tuning?
- Is the canonical space consistent enough across individuals for re-ID?
- How much does pose variation affect UV texture quality?
- What's the minimum number of images/videos for a new species?
- Can we use simpler 2D methods (TPS warping) instead of full 3D?
- How well does self-supervised UV estimation generalize across species?
- Can synthetic 3D animal models provide pre-training signal?

## Testable Hypotheses

1. **3D-Fauna zero-shot**: Pre-trained 3D-Fauna can extract canonical UV maps for lynx images without fine-tuning

2. **Species-specific beats generic**: A canonical model fine-tuned on lynx images will produce better UV maps than a generic quadruped model

3. **Deformable species benefit most**: UV unwrapping will improve lynx re-ID accuracy by >3% but provide minimal benefit for turtles

4. **Cross-species transfer**: UV estimation pre-trained on leopards will transfer to lynxes with minimal fine-tuning due to similar feline body structure

5. **Complementary to global features**: Combining UV-unwrapped local matching with MegaDescriptor will outperform either alone

6. **BANMo for novel body plans**: BANMo trained on 10+ salamander videos will produce usable canonical representations despite novel body plan

7. **Pattern-based sufficiency**: For salamanders, 2D pattern methods will match or exceed 3D approaches in re-ID accuracy

## Connections

- **Based on**:
  - [Pelage Pattern Unwrapping (arXiv 2506.15369)](https://arxiv.org/abs/2506.15369)
  - [3D-Fauna (CVPR 2024)](https://arxiv.org/abs/2401.02400)
  - [BANMo (CVPR 2022)](https://arxiv.org/abs/2112.12761)
  - [DensePose 3D (ICCV 2021)](https://arxiv.org/abs/2109.00033)
  - [Canonical Fields (CVPR 2023)](https://arxiv.org/abs/2212.02493)
  - [BARC (CVPR 2022)](https://arxiv.org/abs/2203.15536)
- **Related to**:
  - [docs/concepts/local-feature-matching-for-wildlife.md](local-feature-matching-for-wildlife.md)
  - [docs/concepts/baks-baus-evaluation-metrics.md](baks-baus-evaluation-metrics.md)
- **Could lead to**: Experiments with 3D-Fauna on lynx, pattern-based methods for salamander, UV unwrapping evaluation

## Resources

**3D Models and Canonical Learning:**
- 3D-Fauna: https://kyleleey.github.io/3DFauna/ | https://github.com/3DAnimals/3DAnimals
- BANMo: https://banmo-www.github.io/ | https://github.com/facebookresearch/banmo
- SMAL: https://smal.is.tue.mpg.de/
- SMALify (fitting SMAL to images): https://github.com/benjiebob/SMALify
- BARC: https://barc.is.tue.mpg.de/
- Canonical Fields: https://ivl.cs.brown.edu/research/canonical-fields.html

**Pose Estimation:**
- DeepLabCut: Multi-animal, customizable keypoints
- SuperAnimal: Foundation model for 45+ species
- SLEAP: Designed for challenging conditions

**Pattern-Based Software:**
- I3S Pattern+: https://reijns.com/i3s/i3s-pattern/
- Wild-ID: SIFT-based, similarity scores 0-1
- HotSpotter: Originally for zebras, general wildlife

**DensePose:**
- Part of Detectron2: `detectron2/projects/DensePose`
