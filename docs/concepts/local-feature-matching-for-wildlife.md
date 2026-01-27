# Concept: Local Feature Matching Modifications for Wildlife Re-ID

**Status**: developing
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

Local feature matching methods (SuperPoint, ALIKED, DISK + LightGlue) were designed for static scenes (buildings, landmarks) but show surprisingly strong zero-shot performance on wildlife re-identification. However, animals present unique challenges: deformable bodies, pose variation, occlusion, and domain gap. This concept explores modifications to adapt local matching for animal patterns, potentially improving both BAKS (known individual matching) and BAUS (unknown individual detection).

The key insight is that local features capture fine-grained pattern details that global descriptors may miss, making them complementary signals. WildFusion demonstrates that fusing local and global features yields 84% accuracy vs 75.5% for global-only.

## Motivation

- **Complementary to global features**: Local matching captures spot/stripe patterns at pixel level
- **Zero-shot capability**: Works across species without retraining
- **Open-set potential**: Match count / geometric consistency could indicate novelty
- **Already integrated**: wildlife-tools supports LightGlue via gluefactory

Current limitations suggest room for improvement:
- LightGlue trained on MegaDepth (static buildings), not deformable animals
- No awareness of animal body vs background
- Repetitive patterns (zebra stripes) cause false matches

## Background

Local feature matching pipeline:
```
Image → Keypoint Detection → Descriptor Extraction → Matching → Geometric Verification
        (SuperPoint)         (256-dim vectors)      (LightGlue)   (RANSAC)
```

Off-the-shelf performance (WildFusion, 17 wildlife datasets):
| Method | Zero-Shot Accuracy |
|--------|-------------------|
| MegaDescriptor-L only | 75.5% |
| LightGlue + ALIKED only | 76.2% |
| Fusion (calibrated) | 84.0% |

- [LightGlue & SuperPoint Reference](docs/references/literature/2025-12-24-lightglue-superpoint-local-features.md)
- [Wildlife Datasets Toolkit](docs/references/literature/2025-12-24-wildlife-datasets-toolkit.md)
- [AnimalCLEF Competition Overview](docs/references/literature/2025-12-24-animalclef-competition-overview.md)

## Open Questions

- Which local descriptor performs best per species? (ALIKED vs SuperPoint vs DISK)
- How many keypoints are optimal? (WildFusion uses 512, but more may help)
- Can we fine-tune LightGlue on wildlife correspondences?
- How to handle species without distinctive patterns (solid-colored fur)?
- What's the best fusion strategy for BAKS vs BAUS optimization?
- Can local match quality indicate unknown individuals (for BAUS)?

## Testable Hypotheses

1. **Segmentation filtering**: Restricting keypoints to animal body (via segmentation mask) will reduce false matches and improve accuracy by 2-5%

2. **Keypoint budget scaling**: Increasing from 512 to 1024-2048 keypoints will improve accuracy on high-detail patterns (turtles, leopards) without hurting low-texture species

3. **Descriptor selection by species**: ALIKED performs best on spotted patterns, SuperPoint on striped patterns, due to their different training distributions

4. **Match count as novelty signal**: Unknown individuals will have systematically fewer high-quality matches to any database image, providing signal for BAUS

5. **Geometric consistency for open-set**: Ratio of inliers (after RANSAC) to total matches correlates with whether query is known vs unknown

## Connections

- **Based on**:
  - [docs/references/literature/2025-12-25-animalclef-2025-winner-solutions.md](../references/literature/2025-12-25-animalclef-2025-winner-solutions.md) - Top teams all used global+local fusion
  - [docs/references/literature/2025-12-24-lightglue-superpoint-local-features.md](../references/literature/2025-12-24-lightglue-superpoint-local-features.md)
  - [docs/references/literature/2025-12-24-wildlife-datasets-toolkit.md](../references/literature/2025-12-24-wildlife-datasets-toolkit.md)
- **Related to**:
  - [docs/concepts/baks-baus-evaluation-metrics.md](baks-baus-evaluation-metrics.md)
  - [docs/concepts/canonical-representations-for-animal-reid.md](canonical-representations-for-animal-reid.md)
  - [docs/concepts/calibration-and-uncertainty-quantification.md](calibration-and-uncertainty-quantification.md)
- **Could lead to**: Experiments on keypoint filtering, descriptor comparison, fusion strategies

## Notes

### Modification Priority (by expected impact)

| Modification | Effort | Expected Gain | Priority |
|--------------|--------|---------------|----------|
| Body segmentation masking | Low | +2-5% | High |
| Increase keypoint budget | Trivial | +1-3% | High |
| Fusion with MegaDescriptor | Low | +8% (known) | High |
| Match count for novelty | Medium | BAUS boost | Medium |
| Fine-tune LightGlue | High | Unknown | Low |
| UV unwrapping preprocessing | High | +5% on deformable | Species-specific |

### Implementation Sketch: Segmentation Masking

```python
from wildlife_tools.features import DeepFeatures
from lightglue import LightGlue, SuperPoint

# 1. Detect keypoints
extractor = SuperPoint(max_num_keypoints=2048)
feats = extractor.extract(image)

# 2. Get segmentation mask (e.g., from SAM or species-specific model)
mask = segment_animal(image)

# 3. Filter keypoints to animal body
valid = mask[feats['keypoints'][:, 1], feats['keypoints'][:, 0]] > 0.5
feats_filtered = {k: v[valid] for k, v in feats.items()}

# 4. Match filtered features
matches = matcher({'image0': feats0_filtered, 'image1': feats1_filtered})
```

### Descriptor Characteristics

| Descriptor | Training Data | Strengths | Weaknesses |
|------------|---------------|-----------|------------|
| SuperPoint | Synthetic + COCO | Robust corners, good on geometric patterns | Restrictive license |
| ALIKED | MegaDepth | Best zero-shot wildlife performance | Less tested |
| DISK | MegaDepth | Differentiable, can fine-tune | Slower |
| SIFT | N/A (hand-crafted) | No domain gap, interpretable | Lower accuracy |

### Species-Specific Considerations

- **High-texture (leopards, turtles)**: More keypoints, local matching dominant
- **Low-texture (seals, primates)**: Fewer keypoints, rely more on global features
- **Repetitive patterns (zebras)**: Need geometric verification, many false matches
- **Deformable bodies (seals, cats)**: Consider UV unwrapping preprocessing
