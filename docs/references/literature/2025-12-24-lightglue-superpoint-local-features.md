# Reference: LightGlue and SuperPoint for Local Feature Matching

**Source**: https://github.com/cvg/LightGlue, https://arxiv.org/abs/2306.13643, https://arxiv.org/abs/1712.07629
**Date Captured**: 2025-12-24
**Type**: paper

## Summary

LightGlue (ICCV 2023) and SuperPoint (CVPR 2018) are complementary methods for local feature detection and matching. SuperPoint is a self-supervised keypoint detector and descriptor that operates on full images in a single forward pass. LightGlue is a lightweight matcher that pairs with SuperPoint (or DISK, ALIKED, SIFT) to establish correspondences between images 4-10x faster than SuperGlue. These methods have proven effective for wildlife re-identification when combined with global descriptors in fusion approaches like WildFusion.

## Key Points

- **SuperPoint**: Self-supervised detector+descriptor, trained via homographic adaptation, ~11ms per image
- **LightGlue**: Adaptive matcher with early stopping, 150 FPS at 1024 keypoints on RTX 3080
- **Wildlife application**: WildFusion achieves 76.2% zero-shot accuracy using local matching alone, 84% with fusion
- **Complementary to global features**: Local matching captures fine-grained patterns that global descriptors may miss
- **Limitation**: Trained on static objects, not optimized for animal pose/lighting variation

## Relevant Sections

### SuperPoint Architecture

```
Input Image → Shared Encoder → [Detector Head, Descriptor Head]
                                    ↓              ↓
                              Keypoints (H/8×W/8)  Descriptors (256-dim)
```

- Fully-convolutional, processes full images (not patches)
- Self-supervised training via homographic adaptation
- Pre-trained on synthetic shapes, then adapted to real images (MS-COCO)
- Outputs semi-dense descriptor map at 1/8 resolution

### LightGlue Architecture & Features

```python
from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image

# Initialize
extractor = SuperPoint(max_num_keypoints=2048).eval().cuda()
matcher = LightGlue(features='superpoint').eval().cuda()

# Extract and match
image0 = load_image('image_0.jpg').cuda()
image1 = load_image('image_1.jpg').cuda()

feats0 = extractor.extract(image0)
feats1 = extractor.extract(image1)
matches01 = matcher({'image0': feats0, 'image1': feats1})
```

**Key parameters:**
| Parameter | Purpose | Default |
|-----------|---------|---------|
| `n_layers` | Attention layers | 9 |
| `depth_confidence` | Early stopping | 0.95 |
| `width_confidence` | Point pruning | 0.99 |
| `filter_threshold` | Match confidence | 0.1 |

**For maximum accuracy:** `depth_confidence=-1, width_confidence=-1`

### Supported Feature Extractors

| Extractor | Type | License |
|-----------|------|---------|
| SuperPoint | Learning-based | Restrictive (MagicLeap) |
| DISK | Learning-based | Apache-2.0 |
| ALIKED | Learning-based | BSD-3 |
| SIFT | Hand-crafted | Open |
| DoGHardNet | Hybrid | - |

### Wildlife Re-Identification Application (WildFusion)

WildFusion fuses global descriptors (MegaDescriptor, DINOv2) with local matching (LightGlue):

```
Image Pair → [Global Similarity (MegaDescriptor)]  → Calibrated
           → [Local Similarity (LightGlue+ALIKED)] → Fusion → Final Score
```

**Settings used:**
- 512 keypoints maximum
- Images resized to 512×512
- Local descriptors: ALIKED, DISK, SuperPoint

**Results on 17 wildlife datasets:**
| Method | Accuracy |
|--------|----------|
| MegaDescriptor-L only | 75.5% |
| Local matching only (zero-shot) | 76.2% |
| WildFusion (calibrated fusion) | 84.0% |

### Limitations for Wildlife

> "LightGlue and LoFTR were originally trained on datasets featuring static objects. Therefore, they are not optimized for matching animals, where the same animal can be observed in various poses, lighting conditions and with occlusions."

**Potential improvements:**
- Fine-tune local matchers on wildlife data
- Use pose-invariant keypoint selection
- Combine with viewpoint-aware global features

## Connections

- **Related concepts**: [docs/concepts/baks-baus-evaluation-metrics.md](../../concepts/baks-baus-evaluation-metrics.md)
- **Related references**: [docs/references/literature/2025-12-24-wildlife-datasets-toolkit.md](2025-12-24-wildlife-datasets-toolkit.md)
- **Informs experiments**: Local+global feature fusion, keypoint-based matching for open-set detection

## Raw Notes

### Installation

```bash
# LightGlue
git clone https://github.com/cvg/LightGlue.git && cd LightGlue
python -m pip install -e .

# Or via HuggingFace Transformers
pip install transformers
```

### Performance Benchmarks (RTX 3080)

| Keypoints | FPS |
|-----------|-----|
| 512 | 200+ |
| 1024 | 150 |
| 2048 | 100 |
| 4096 | 50 |

### PyTorch 2.0 Compilation

```python
matcher = matcher.eval().cuda()
matcher.compile(mode='reduce-overhead')  # Additional speedup
```

### Citations

```bibtex
@inproceedings{lindenberger2023lightglue,
  author = {Lindenberger, Philipp and Sarlin, Paul-Edouard and Pollefeys, Marc},
  title = {{LightGlue: Local Feature Matching at Light Speed}},
  booktitle = {ICCV},
  year = {2023}
}

@inproceedings{detone2018superpoint,
  author = {DeTone, Daniel and Malisiewicz, Tomasz and Rabinovich, Andrew},
  title = {SuperPoint: Self-Supervised Interest Point Detection and Description},
  booktitle = {CVPR Workshops},
  year = {2018}
}
```

### Relevance to AnimalCLEF

1. **Open-set detection**: Local matching can help identify if patterns exist in database (novelty detection)
2. **Species-agnostic**: Works across species without retraining
3. **Complementary signal**: Fusing with MegaDescriptor could improve both BAKS and BAUS
4. **Wildlife-tools integration**: Already supported via gluefactory
