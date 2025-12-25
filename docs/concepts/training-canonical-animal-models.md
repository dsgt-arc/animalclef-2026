# Concept: Training Canonical 3D Animal Models from Images

**Status**: nascent
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

This concept documents the **practical process** of training a canonical 3D model for a single animal species from images or videos. The goal is to create a pose-invariant representation that can be used for UV texture extraction in re-identification. We compare three approaches: BANMo (video-based, per-instance), 3D-Fauna (image-based, multi-species), and BARC/SMAL (parametric model fitting).

**Bottom line**: For a new species, 3D-Fauna is likely the most practical starting point if it's a quadruped. For highly deformable species (seals), BANMo with custom videos may be needed. **For pattern-based species (salamanders, newts), skip 3D entirely—existing 2D methods achieve 95-99%+ accuracy.**

## Motivation

For AnimalCLEF species (lynx, turtle, salamander), we need canonical representations for pose-invariant matching. Current options:

| Species | Body Type | Best Approach |
|---------|-----------|---------------|
| Eurasian lynx | Quadruped, deformable | 3D-Fauna (may already cover felines) |
| Sea turtle | Rigid shell + flippers | Pattern-based (shell patterns are stable) |
| Salamander | Elongated, distinctive patterns | **Pattern-based** (I3S, Wild-ID, or deep learning) |

## Background

### The Three Main Approaches

#### 1. BANMo (Video-Based, Per-Instance)

**What it does**: Builds animatable 3D model from multiple casual videos of the same subject.

**Pipeline**:
```
Videos → Preprocessing → Optimization → Canonical NeRF + Skinning
           ↓
    - RGB frames
    - Segmentation masks
    - Optical flow
    - DensePose features
```

**Requirements**:
- Multiple videos (10-11 recommended) of target species/individual
- ~8GB preprocessed data per sequence
- 2× V100 GPUs, 4-12 hours training

**Strengths**: High fidelity, no template needed, handles novel species
**Weaknesses**: Needs many videos, computationally heavy, per-instance

#### 2. 3D-Fauna (Image-Based, Multi-Species)

**What it does**: Learns shared model across 100+ species from web images.

**Dataset**: 78,168 images across 128 quadruped species

**Pipeline**:
```
Single Image → DINO Features → Query SBSM → Base Shape + Deformation → 3D Mesh
                    ↓
              Memory bank of K=60 learned shape bases
```

**Requirements**:
- Images with segmentation masks (automatic)
- DINO-ViT features (pre-computed)
- Single A40 GPU, ~5 days training (but pre-trained available)

**Strengths**: Works from single image, generalizes across species, fast inference
**Weaknesses**: Quadrupeds only, struggles with highly deformable poses

#### 3. BARC/SMAL (Parametric Model Fitting)

**What it does**: Fits predefined parametric model (SMAL) to images.

**Pipeline**:
```
Image → Keypoint Detection → SMAL Fitting → Posed Mesh
              ↓
    Requires keypoint annotations or detector
```

**Requirements**:
- Keypoint annotations (manual or from detector)
- Pre-trained SMAL model
- Breed/species labels helpful (BARC)

**Strengths**: Fast inference, well-understood, explicit shape model
**Weaknesses**: Fixed skeleton topology, limited to supported species

## Practical Process: Training for a New Species

### Option A: Use Pre-trained 3D-Fauna (Recommended for Quadrupeds)

**If your species is covered or similar to a covered species:**

```bash
# 1. Download pre-trained model
git clone https://github.com/3DAnimals/3DAnimals
cd 3DAnimals
# Download weights from provided link

# 2. Prepare your image
# - Resize to 256×256
# - Generate mask (SAM or species-specific segmentor)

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
# ... segment each image

# 3. Extract DINO features
import torch
from transformers import ViTModel
dino = ViTModel.from_pretrained('facebook/dino-vits16')
features = dino(images).last_hidden_state

# 4. Fine-tune the model
# Modify config to add new species
# Train for additional iterations (1-2 days on A40)
```

**Data Requirements**:
- 500-1000 images per species (more is better)
- Diverse poses and viewpoints
- Clean backgrounds preferred but not required

### Option C: Train BANMo from Scratch (For Novel Body Plans)

**Required for salamanders, seals, or other non-quadrupeds:**

#### Step 1: Collect Videos
```
- 10-15 videos of the species
- Different individuals acceptable (learns shared shape)
- 30-60 seconds each
- Various poses and movements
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

# Get DensePose features (may need to train for new species)
python preprocess/run_densepose.py --seqname salamander
```

**Challenge**: DensePose trained on humans/chimps—may not work for salamanders.

**Workaround**: Use generic feature extractor (DINO) instead of DensePose.

#### Step 3: Train
```bash
# Short schedule (4 hours, 2× V100)
bash scripts/template.sh 0,1 salamander 10001 "no" "no"

# Full schedule (12 hours, higher quality)
bash scripts/template-long.sh 0,1 salamander 10001 "no" "no"
```

#### Step 4: Extract Canonical Representation
```python
# Load trained model
model = BANMo.load('salamander_model.pth')

# For each query image:
canonical_points = model.deform_to_canonical(image)
uv_coords = model.get_uv_coordinates(canonical_points)
texture = model.sample_texture(image, uv_coords)
```

## Challenges and Limitations

### General Challenges

| Challenge | Description | Mitigation |
|-----------|-------------|------------|
| **Data scarcity** | Rare species have few images | Use video frames, augmentation |
| **Pose ambiguity** | Left/right confusion in side views | Multi-view training data |
| **Occlusion** | Self-occlusion, environmental | More training data, masking |
| **Deformability** | Cats, seals curl unpredictably | BANMo > 3D-Fauna for these |
| **Non-quadrupeds** | Fixed skeleton assumptions | Custom architectures needed |

### Species-Specific Challenges

**Lynx**:
- Highly deformable (feline flexibility)
- 3D-Fauna may struggle with curled poses
- Consider fine-tuning on cat videos

**Sea Turtle**:
- Rigid shell simplifies shape
- Main challenge: flipper articulation
- May not need full 3D model—shell pattern is stable

**Salamander**:
- Elongated body, unusual skeleton
- No existing model covers this body plan
- Likely needs BANMo or custom approach
- Alternative: 2D pose normalization (simpler)

### Computational Requirements

| Method | GPU | VRAM | Training Time | Inference |
|--------|-----|------|---------------|-----------|
| 3D-Fauna (pre-trained) | Any | 8GB | 0 | Seconds |
| 3D-Fauna (fine-tune) | A40 | 48GB | 1-5 days | Seconds |
| BANMo (short) | 2× V100 | 32GB | 4 hours | Seconds |
| BANMo (full) | 2× V100 | 32GB | 12 hours | Seconds |
| SMAL fitting | Any | 4GB | 0 | Seconds |

## Open Questions

- Can 3D-Fauna generalize to lynx without fine-tuning?
- Is the canonical space consistent enough across individuals for re-ID?
- How much does pose variation affect UV texture quality?
- Can we use simpler 2D methods (TPS warping) instead of full 3D?
- What's the minimum number of images/videos for a new species?

## Testable Hypotheses

1. **3D-Fauna covers lynx**: Pre-trained 3D-Fauna will produce reasonable canonical shapes for lynx images without any fine-tuning

2. **Quality scales with data**: Fine-tuning on 1000 lynx images will produce better canonical shapes than 100 images, measurable by reconstruction error

3. **Canonical consistency**: UV textures from the same individual in different poses will be more similar than UV textures from different individuals

4. **3D vs 2D tradeoff**: Full 3D canonicalization provides marginal benefit over 2D affine normalization for species with limited pose variation (turtles)

5. **BANMo for salamanders**: BANMo trained on 10+ salamander videos will produce usable canonical representations despite novel body plan

## Connections

- **Based on**:
  - [3D-Fauna (CVPR 2024)](https://arxiv.org/abs/2401.02400)
  - [BANMo (CVPR 2022)](https://arxiv.org/abs/2112.12761)
  - [BARC (CVPR 2022)](https://arxiv.org/abs/2203.15536)
  - [docs/references/literature/2025-12-24-densepose-animal-applications.md](../references/literature/2025-12-24-densepose-animal-applications.md)
- **Related to**:
  - [docs/concepts/learned-canonical-animal-shapes.md](learned-canonical-animal-shapes.md)
  - [docs/concepts/uv-unwrapping-deformable-animals.md](uv-unwrapping-deformable-animals.md)
- **Could lead to**: Experiments with 3D-Fauna on lynx, BANMo on salamander videos

## Notes

### Quick Decision Tree

```
Does species have distinctive spot/stripe patterns?
├── Yes → Use pattern-based methods (I3S, Wild-ID, or deep learning)
│         No 3D needed! See "Pattern-Based Species" section below.
│
└── No/Unclear → Is your species a quadruped?
                 ├── Yes → Is it similar to species in 3D-Fauna?
                 │         ├── Yes → Use pre-trained 3D-Fauna
                 │         └── No → Fine-tune 3D-Fauna
                 └── No → Do you have videos?
                           ├── Yes → Use BANMo
                           └── No → Collect videos or use 2D normalization
```

### Data Collection Tips

1. **Diversity over quantity**: 500 diverse poses > 2000 similar poses
2. **Video frames**: 10 second video at 10fps = 100 images with temporal consistency
3. **Multiple individuals**: Helps learn species-general shape vs individual variation
4. **Clean backgrounds**: Not required but reduces mask errors
5. **Consistent scale**: Helps if animals fill similar portion of frame

### Resources

```bash
# 3D-Fauna
git clone https://github.com/3DAnimals/3DAnimals

# BANMo
git clone https://github.com/facebookresearch/banmo

# SMAL / BARC
https://smal.is.tue.mpg.de/
https://barc.is.tue.mpg.de/
```

### Alternative: Skip 3D, Use 2D Normalization

For species where 3D is overkill or impractical:

```python
# Thin Plate Spline warping based on keypoints
from scipy.interpolate import Rbf

def warp_to_canonical(image, keypoints, canonical_keypoints):
    """Warp image so detected keypoints align with canonical positions."""
    # Fit TPS for x and y separately
    rbf_x = Rbf(keypoints[:, 0], keypoints[:, 1], canonical_keypoints[:, 0])
    rbf_y = Rbf(keypoints[:, 0], keypoints[:, 1], canonical_keypoints[:, 1])

    # Apply to all pixels
    warped = apply_tps_transform(image, rbf_x, rbf_y)
    return warped
```

This is simpler but requires reliable keypoint detection.

### Pattern-Based Species: Skip 3D Entirely

For species with distinctive spot/stripe patterns (salamanders, newts, some turtles), **3D canonical models are unnecessary**. The patterns themselves are unique identifiers, and existing 2D methods handle pose variation implicitly.

#### Why Pattern-Based Methods Work

1. **Patterns are fingerprints**: Belly/dorsal spots are unique and stable over time
2. **SIFT/SURF are pose-invariant**: Keypoint methods handle rotation/scale by design
3. **Decades of validation**: Ecologists have used photo-ID on amphibians since 2000s
4. **High accuracy**: 95-99%+ without any pose normalization

#### Available Software for Amphibians

| Software | Method | Species | Accuracy | Notes |
|----------|--------|---------|----------|-------|
| **I3S Pattern+** | SURF keypoints | Newts, toads, salamanders | 95%+ | Free, minimal preprocessing |
| **Wild-ID** | SIFT keypoints | General amphibians | 99%+ | Geometric consistency check |
| **AmphIdent** | Pattern matching | Fire salamanders, newts | High | Species-specific modules |
| **HotSpotter** | SIFT + LNBNN | General wildlife | 90%+ | Originally for zebras |

**Resources:**
- I3S Pattern+: https://reijns.com/i3s/i3s-pattern/
- Wild-ID: Uses SIFT, similarity scores 0-1

#### Deep Learning for Pattern Species

For large-scale or higher accuracy, train a CNN classifier:

```python
import timm
import albumentations as A

# Japanese giant salamander study achieved 99.86% accuracy
# using EfficientNetV2 on head spot patterns

# 1. Preprocessing: crop to pattern region
def extract_pattern_region(image, mask):
    """Crop to belly/dorsal pattern area."""
    bbox = get_bounding_box(mask)
    cropped = image[bbox]
    # Optional: align to principal axis
    return align_to_axis(cropped, mask[bbox])

# 2. Heavy augmentation (handles pose implicitly)
transforms = A.Compose([
    A.RandomRotate90(p=1.0),  # Critical for pose invariance
    A.RandomCrop(height=224, width=224),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    A.GaussianNoise(var_limit=(10, 50)),
    A.Normalize(),
])

# 3. Train as classification (individual ID as class)
model = timm.create_model('tf_efficientnetv2_s',
                          pretrained=True,
                          num_classes=num_individuals)

# 4. For open-set: use as feature extractor + similarity
features = model.forward_features(image)
similarity = cosine_similarity(query_features, gallery_features)
```

**Key insight**: Rotation augmentation during training handles pose variation—no explicit normalization needed.

#### Simple Preprocessing Pipeline

```python
import cv2
import numpy as np

def preprocess_salamander(image, mask):
    """
    Minimal preprocessing for pattern-based matching.
    No 3D model needed.
    """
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
    resized = cv2.resize(cropped, (256, 256))

    return resized

def extract_belly_region(image, keypoints=None):
    """
    Extract belly pattern region if keypoints available.
    Many salamander studies focus on ventral patterns.
    """
    if keypoints is not None:
        # Use keypoints to define belly region
        belly_bbox = compute_belly_bbox(keypoints)
        return image[belly_bbox]
    else:
        # Assume belly is middle 60% of body
        h, w = image.shape[:2]
        return image[int(0.2*h):int(0.8*h), :]
```

#### When to Use Pattern-Based vs 3D

| Criterion | Pattern-Based | 3D Canonical |
|-----------|---------------|--------------|
| Species has spots/stripes | ✅ Use this | Overkill |
| Patterns are stable over time | ✅ Use this | Not needed |
| Need pose-invariant texture | Maybe | ✅ Use this |
| Body is highly deformable | ✅ Often sufficient | May help |
| Have videos | Not needed | Enables BANMo |
| Have only images | ✅ Works great | 3D-Fauna or pattern |

#### Salamander-Specific Recommendations

1. **Use belly patterns**: Most distinctive, well-studied
2. **I3S Pattern+ for quick start**: No training, works immediately
3. **EfficientNet for scale**: Train on your dataset for 99%+ accuracy
4. **Heavy rotation augmentation**: Handles pose without explicit normalization
5. **Consider LightGlue**: Already in wildlife-tools, may work well

#### Accuracy Benchmarks from Literature

| Study | Species | Method | Accuracy |
|-------|---------|--------|----------|
| Takaya et al. 2023 | Japanese giant salamander | EfficientNetV2 | 99.86% |
| Mettouris et al. 2016 | Alpine/smooth newts | Wild-ID | 99%+ |
| Gamble et al. 2008 | Marbled salamander | Custom SIFT | 95% in top 10 |
| PMC 2024 | Fire salamander | I3S Pattern+ | High |

The evidence is clear: **for salamanders, the problem is solved with 2D methods**.
