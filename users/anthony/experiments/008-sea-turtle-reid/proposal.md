# Proposal: Sea Turtle Re-Identification via 3D Head Reconstruction

**Status**: in-progress
**Created**: 2026-03-25
**Author**: anthony

## Hypothesis

A learned 3D model of sea turtle heads — trained via differentiable rendering
against silhouette masks — can produce canonical UV-space texture maps that
enable robust re-identification across viewpoints. Averaging shape embeddings
across images of the same individual yields a representative head geometry,
analogous to Fauna 3D's approach for quadrupeds.

## Background

### Why 3D for turtles?

Sea turtles have distinctive **facial scute patterns** (scale arrangements
unique per individual) that marine biologists have used for manual ID for
decades. The challenge is viewpoint variation: the same turtle photographed
from the left, right, or above looks very different in 2D.

Mapping head textures to a canonical UV space normalizes viewpoint, making
pattern matching trivial. This is the same insight behind experiments 002-003
(lynx texture stitching via Fauna 3D), but turtles are actually **easier**:

- **Rigid geometry**: turtle heads don't articulate like quadruped bodies
- **No skinning/joints needed**: drop Fauna's most complex component
- **Single species**: no multi-species shape bank required
- **Strong supervision signal**: 8,729 training images with SAM-derivable masks

### Why not use Fauna 3D directly?

Fauna is restricted to quadrupeds (128 land species). Turtles have a
fundamentally different body plan. But Fauna's **approach** (learned deformable
mesh + differentiable rendering + shape averaging) transfers perfectly.

### Research findings

**External codebases evaluated:**
- CMR, UMR, A-CSM, LASSIE, SAOR — all dead/unmaintained (Python 2.7, old CUDA)
- UNICORN (ECCV 2022) — clean but unmaintained, rigid-object focus
- SoftRas + CMR fork — mature renderer but needs modernization
- No existing turtle/reptile 3D reconstruction work exists

**Conclusion: reuse 3DAnimals (vendored) as MagicPony configuration.**

## Architecture

### Approach: MagicPony on 3DAnimals with articulation disabled

The 3DAnimals codebase already contains MagicPony — a single-category variant
of Fauna that's only 18 lines on top of the shared `AnimalModel` base. The
full rendering pipeline, DMTet mesh extraction, and training loop are shared
infrastructure (~5800 lines). We add ~630 lines of turtle-specific glue code.

```
vendor/3DAnimals/           ← untouched, used as library via sys.path
  model/
    models/MagicPony.py     ← 18 lines, our entry point
    models/AnimalModel.py   ← rendering, losses, training (862 lines)
    predictors/             ← shape + instance prediction
    geometry/dmtet.py       ← SDF → mesh extraction
    render/                 ← nvdiffrast pipeline (12 files)

008-sea-turtle-reid/
  src/turtle_reid/          ← our code (~630 lines)
    data.py                 ← turtle head crops + SAM masks dataset
    config/                 ← Hydra YAMLs (MagicPony, no articulation)
    train.py                ← entry point: sys.path + Hydra + Trainer
    infer.py                ← checkpoint → mesh + texture + camera
    uv.py                   ← cylindrical UV projection (from exp 002)
    embed.py                ← UV texture → embedding for matching
    match.py                ← pairwise re-ID (descriptors or cosine)
    cli.py                  ← typer CLI: train, infer, embed, match
```

### Pipeline

```
                        TRAINING (self-supervised, no 3D labels)
                        ========================================

Turtle head crop (RGB)
  → DINO-ViT features (frozen)
  → Shape MLP → SDF → DMTet mesh (learned canonical shape)
  → Instance deformation (per-image vertex displacement)
  → Camera prediction (viewpoint network)
  → nvdiffrast render → predicted silhouette + RGB
  → Loss: silhouette vs SAM mask + RGB reconstruction + regularizers


                        INFERENCE (re-ID)
                        =================

Test image → crop head → forward pass → mesh + camera + texture
  → Project texture to canonical UV (cylindrical)
  → Match UV textures across images
     Option A: local descriptors (SuperPoint/SIFT on UV map)
     Option B: learned embedding (small CNN on UV map → vector)
     Option C: direct cosine similarity of UV pixel arrays
```

### Key design decisions

1. **3DAnimals as vendor library** (not a package): `sys.path` insertion,
   imports from `model.*` directly. Keeps vendor untouched and updatable.

2. **Articulation disabled via config**: `enable_articulation: false` in Hydra
   YAML. skinning.py is imported but never called. No code changes to 3DAnimals.

3. **Shape averaging**: after training, run inference on all images of an
   identity, average the shape embedding → canonical mesh for that individual.
   Species-level average → universal turtle head template.

4. **Cylindrical UV projection**: `u = atan2(z, x)`, `v = y/extent`.
   Proven in exp 002 for lynx. Natural for head-shaped objects.

### Modules

| Module | Lines | Description |
|--------|-------|-------------|
| `data.py` | ~100 | Dataset: turtle head crops + SAM masks, matches `ImageDataset` format |
| `config/` | ~80 | Hydra YAMLs: MagicPony with articulation off, turtle paths, schedule |
| `train.py` | ~60 | Entry point: sys.path, Hydra compose, calls 3DAnimals Trainer |
| `infer.py` | ~120 | Load checkpoint, single image → mesh + texture + camera pose |
| `uv.py` | ~80 | Project image pixels onto canonical UV (cylindrical projection) |
| `embed.py` | ~60 | UV texture → re-ID embedding (flatten or small CNN encoder) |
| `match.py` | ~80 | Pairwise matching: local descriptors or embedding cosine sim |
| `cli.py` | ~50 | Typer CLI: `train`, `infer`, `embed`, `match` subcommands |
| **Total** | **~630** | Turtle-specific code only; 3DAnimals provides ~5800 lines |

### Dependencies

| Package | Purpose | Notes |
|---------|---------|-------|
| torch, torchvision | Core ML | Already available |
| nvdiffrast | Differentiable rasterization | 3DAnimals requirement |
| pytorch3d | 3D vision utilities | 3DAnimals requirement |
| hydra-core, omegaconf | Config management | 3DAnimals requirement |
| accelerate | Distributed training | 3DAnimals requirement |
| timm | DINO-ViT backbone | Already available |
| typer, tqdm, pillow | CLI + utilities | Standard |

## Data Preparation

### Step 1: Head detection + cropping

Options (in order of effort):
1. **Manual bounding boxes** on ~50 images → train a simple detector
2. **SAM with box prompts** — draw rough boxes, SAM refines
3. **GroundingDINO + SAM** — text prompt "turtle head" → auto-crop

For initial prototyping, manual crops on a small subset are fine.

### Step 2: Silhouette masks

Run SAM on head crops → binary masks. These are the training supervision
signal (no 3D ground truth needed).

### Step 3: DINO features (optional precompute)

Extract DINO-ViT features for all crops and cache to disk. Speeds up
training since the backbone is frozen.

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | Adjusted Rand Index (competition metric) |
| Rank-1 | Top-1 retrieval accuracy on known identities |
| Coverage | % of test images where head is detectable |
| UV consistency | Same individual's UV textures should be similar across views |

### Baselines

- WildFusion pipeline (experiment 004): ARI = 0.206 on full dataset
- MegaDescriptor embeddings (no 3D): TBD
- Head crops + cosine similarity (no 3D, just crops): TBD

### Success criteria

- **Confirm if**: UV textures show clear, consistent scute patterns across
  views of the same individual; ARI > 0.3 on SeaTurtleID subset
- **Reject if**: Head detection coverage < 50%, or 3D reconstruction produces
  blobby textures that can't distinguish individuals
- **Pivot to 2D if**: 3D reconstruction is too slow/unstable but head crops
  alone improve over full-image embeddings

## Implementation Plan

### Phase 1: Data prep (current)
- [ ] Inspect SeaTurtleID2022 images — assess head visibility and view distribution
- [ ] Crop heads from a small subset (~50 images) for prototyping
- [ ] Generate SAM masks on head crops

### Phase 2: Training
- [ ] Write `data.py` dataset class
- [ ] Create Hydra configs (MagicPony, articulation off)
- [ ] Write `train.py` entry point
- [ ] Train on head crops, verify silhouette loss converges
- [ ] Inspect learned mesh — does it look like a turtle head?

### Phase 3: UV extraction + re-ID
- [ ] Write `infer.py` + `uv.py` — extract canonical UV textures
- [ ] Verify UV consistency: same individual across views
- [ ] Write `embed.py` + `match.py` — re-ID pipeline
- [ ] Evaluate ARI on SeaTurtleID test set

### Phase 4: Scale up
- [ ] Train head detector on full dataset
- [ ] Run full pipeline on all 8,729 + 500 images
- [ ] Compare against baselines
