# Reference: DensePose and Applications to Animals

**Source**: https://arxiv.org/abs/1802.00434, https://arxiv.org/abs/2003.00080, https://arxiv.org/abs/2011.12438, https://arxiv.org/abs/2109.00033
**Date Captured**: 2025-12-24
**Type**: paper

## Summary

DensePose establishes dense correspondences between 2D image pixels and 3D surface geometry, originally for humans (CVPR 2018) but extended to animals through transfer learning (CVPR 2020), continuous surface embeddings (NeurIPS 2020), and 3D lifting (ICCV 2021). The core insight is mapping every visible pixel to UV coordinates on a canonical 3D mesh, enabling pose-invariant representations. For animal re-identification, this provides a principled way to normalize deformable body patterns before feature matching.

## Key Points

- **Dense correspondence**: Maps every pixel to (part, u, v) coordinates on a 3D surface mesh
- **Transfer to animals**: Chimpanzee models trained by aligning to human mesh + pseudo-labels
- **CSE framework**: Learns embeddings for mesh vertices AND image pixels simultaneously—scales to multiple species
- **Weakly supervised 3D**: DensePose 3D reconstructs articulated objects from 2D annotations only
- **Part of Detectron2**: Production-ready implementation with pre-trained models

## Relevant Sections

### DensePose Core Architecture (CVPR 2018)

**Task**: Map RGB image → dense (I, U, V) coordinates where:
- I = body part index (1-24 for humans)
- U, V = local coordinates within that part

**Architecture**: DensePose-RCNN (Mask-RCNN variant)
```
Image → Backbone (ResNet-FPN) → RoI Pooling → Three Heads:
                                               ├── Part Classification (I)
                                               ├── U Regression
                                               └── V Regression
```

**Dataset**: DensePose-COCO with 50K images, manually annotated correspondences

**Annotation Pipeline**:
1. Annotators delineate visible body parts
2. Annotators click corresponding points on 3D model
3. Inpainting network fills missing values

### Transfer to Animals (CVPR 2020)

**Problem**: Collecting dense annotations for every animal species is impractical

**Solution**: Transfer from humans to "proximal" animal classes (similar topology)

**Four-Step Approach**:
1. **Geometric alignment**: Design animal mesh with compatible UV mapping to human mesh
2. **Multi-head R-CNN**: Architecture that transfers multiple tasks between classes
3. **Source selection**: Find which known classes transfer best to target animal
4. **Pseudo-labels**: Self-calibrated uncertainty heads generate quality-graded labels

**Pipeline**:
```
Stage 1: Train master model on humans (full DensePose) + animals (segmentation only)
Stage 2: Teacher-student refinement with pseudo-labels
```

**Dataset**: DensePose-Chimps benchmark for quantitative evaluation

**Key Insight**: Purchased 3D chimpanzee model → manually mapped points to human DensePose model → enables interpretation of predictions as chimp body locations

### Continuous Surface Embeddings (NeurIPS 2020)

**Motivation**: Previous approaches were ad-hoc per species; need scalable solution

**Method**: Learn embeddings for both mesh vertices and image pixels, then match them
```
Mesh Vertices → Vertex Embeddings (learned)
Image Pixels  → Pixel Embeddings (CNN)
                     ↓
           Correspondence via similarity
```

**Advantages**:
- Conceptually simpler than chart-based approach
- Directly extends to multi-class problems
- One predictor can serve multiple species
- No manual chart design needed

**Training**:
- Soft assignment loss between pixel and vertex embeddings
- Optional cycle losses for consistency
- Can fine-tune from human CSE to animals

### DensePose 3D (ICCV 2021)

**Problem**: Previous work produces 2D UV maps, not full 3D reconstruction

**Method**: Lift 2D DensePose to 3D using:
- Category-specific 3D template mesh
- Learned soft partition into rigid parts
- Monocular reconstruction network predicting part motions

**Key Feature**: Weakly supervised—learns from 2D image annotations only, no 3D scans required

**Applicability**: Works for humans AND animals (any articulated object with template mesh)

### Practical Usage (Detectron2)

**Installation**:
```bash
pip install detectron2
# DensePose is included as a project
```

**Inference**:
```bash
python apply_net.py show configs/densepose_rcnn_R_50_FPN_s1x.yaml \
    model.pth input.jpg dp_segm,bbox --output output.png
```

**Key Scripts**:
- `train_net.py` - Training
- `apply_net.py` - Inference/visualization
- `query_db.py` - Database queries

**Available Model Types**:
- Chart-based (I, U, V predictions)
- CSE-based (continuous embeddings)
- Human models (pre-trained)
- Animal models (chimpanzee, can extend to others)

## Connections

- **Related concepts**:
  - [docs/concepts/canonical-representations-for-animal-reid.md](../../concepts/canonical-representations-for-animal-reid.md)
  - [docs/concepts/local-feature-matching-for-wildlife.md](../../concepts/local-feature-matching-for-wildlife.md)
- **Informs experiments**: UV-based preprocessing for lynx/seal re-ID, pose-invariant feature extraction

## Raw Notes

### UV Mapping Visualization

```
Human Body Partitioned into 24 Charts:

     Head(1,2)          Each part has local (u,v) ∈ [0,1]²
        │
   ┌────┴────┐
   │  Torso  │         UV coordinates are continuous
   │ (3,4)   │         within each part
   ├────┬────┤
   │    │    │
  Arms  │  Arms        Cross-part boundaries handled
 (5-8)  │ (9-12)       by part classification head
        │
   ┌────┴────┐
   │  Legs   │
   │(13-24)  │
   └─────────┘
```

### Extending to New Animal Species

**Requirements**:
1. 3D mesh of target species (can purchase or use SMAL-family models)
2. Segmentation annotations (much cheaper than full DensePose)
3. Small validation set with dense annotations (optional, for evaluation)

**Steps**:
1. Align new mesh to human/chimp mesh (establish correspondences)
2. Train multi-head model: human DensePose + animal segmentation
3. Generate pseudo-labels using uncertainty-weighted predictions
4. Refine with pseudo-labels

### CSE vs Chart-Based Comparison

| Aspect | Chart-Based | CSE |
|--------|-------------|-----|
| Output | Part + (U,V) | Embedding vector |
| Multi-class | Separate models | Single model |
| Manual work | Design charts | Provide mesh only |
| Scalability | Low | High |
| Accuracy | Slightly higher | Comparable |

### Relevance to AnimalCLEF

**Direct applications**:
1. **Preprocessing**: Apply DensePose → unwrap texture → match in UV space
2. **Part-aware features**: Extract features per body part, match part-to-part
3. **Pose normalization**: Warp all images to canonical pose before global descriptor

**Species considerations**:
- Lynx: Could transfer from human/chimp (quadruped adaptation needed)
- Turtle: Different topology, may need custom mesh
- Salamander: Highly deformable, good candidate for UV approach

**Potential pipeline**:
```
Image → Segmentation → DensePose CSE → UV Texture → LightGlue Matching
                            ↓
                    MegaDescriptor (global)
                            ↓
                      Fusion → Re-ID
```

### Citations

```bibtex
@inproceedings{guler2018densepose,
  title={DensePose: Dense Human Pose Estimation in the Wild},
  author={G{\"u}ler, R{\i}za Alp and Neverova, Natalia and Kokkinos, Iasonas},
  booktitle={CVPR},
  year={2018}
}

@inproceedings{sanakoyeu2020transferring,
  title={Transferring Dense Pose to Proximal Animal Classes},
  author={Sanakoyeu, Artsiom and Khalidov, Vasil and McCarthy, Maureen S and Vedaldi, Andrea and Neverova, Natalia},
  booktitle={CVPR},
  year={2020}
}

@inproceedings{neverova2020continuous,
  title={Continuous Surface Embeddings},
  author={Neverova, Natalia and Novotn{\`y}, David and Vedaldi, Andrea},
  booktitle={NeurIPS},
  year={2020}
}

@inproceedings{shapovalov2021densepose3d,
  title={DensePose 3D: Lifting Canonical Surface Maps of Articulated Objects to the Third Dimension},
  author={Shapovalov, Roman and Vetrov, Dmitry and Vedaldi, Andrea},
  booktitle={ICCV},
  year={2021}
}
```

### Additional Resources

- **Detectron2 DensePose**: https://github.com/facebookresearch/detectron2/tree/main/projects/DensePose
- **DensePose Evolution (Animals)**: https://github.com/asanakoy/densepose-evolution
- **Project Page**: http://densepose.org
- **CSE Documentation**: https://github.com/facebookresearch/detectron2/blob/main/projects/DensePose/doc/DENSEPOSE_CSE.md
