# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working Directory

Always `cd` to this experiment root before running commands:
```
/storage/project/ps-dsgt_clef2026-0/amiyaguchi3/animalclef-2026/users/anthony/experiments/008-sea-turtle-reid
```

## Architecture

3D head reconstruction for sea turtle re-identification using MagicPony
(single-category variant of Fauna 3D). The 3DAnimals vendor code provides the
rendering pipeline; this experiment adds turtle-specific data prep and re-ID.

```
vendor/3DAnimals/           ← untouched library, imported via sys.path
  model/models/MagicPony.py ← 18-line wrapper over shared AnimalModel
  model/models/AnimalModel.py ← rendering, losses, training (862 lines)
  model/predictors/         ← shape + instance prediction
  model/geometry/dmtet.py   ← SDF → mesh extraction
  model/render/             ← nvdiffrast pipeline

008-sea-turtle-reid/        ← this experiment
  scripts/                  ← data exploration + preparation
  config/                   ← Hydra YAMLs for MagicPony
  jobs/                     ← SLURM sbatch scripts
  src/turtle_reid/          ← re-ID pipeline code
  artifacts/                ← outputs (masks, models, detections)
```

### 3DAnimals Integration Pattern

From experiment 002 (lynx texture stitching):
- `sys.path.insert(0, "vendor/3DAnimals")` to import `model.*`
- Context manager `cd` to `vendor/3DAnimals/` when building model (needs `data/tets/256_tets.npz`)
- Hydra config via `GlobalHydra.instance().clear()` then `compose()`
- `torch.load(..., weights_only=False)` for legacy checkpoints

### MagicPony Key Config

Articulation is disabled for rigid turtle heads:
```yaml
model:
  cfg_predictor_instance:
    enable_articulation: false
```
This is gated at `InstancePredictorBase.py:688` — skinning.py is imported but never called.

## SLURM Jobs

All compute must run via salloc (interactive) or sbatch (batch). Never run on login node.

```bash
# Data preparation (GPU for SAM masks)
sbatch jobs/run-prepare-data.sbatch --max-images 200 --skip-test

# Training (future)
sbatch jobs/run-train.sbatch
```

## Data

### SeaTurtleID2022
- **Images are already head crops** — no head detection needed
- Train: ~7,240 images, 438 identities, organized as `train/{identity}/{image}.JPG`
- Test: 500 images, flat directory
- Sizes: 16px–2000px (median ~200px), all resized to 256×256 for MagicPony
- Species: all loggerhead turtles
- Orientations: left (29%), right (25%), topleft (16%), topright (17%), top (10%)
- Location: `~/scratch/animalclef-2026/data/animal-clef-2026/images/SeaTurtleID2022/`

### MagicPony ImageDataset Format
Each sample is a directory with:
```
sample_dir/
  rgb.png          # 256×256 RGB
  mask.png         # 256×256 binary silhouette (from SAM)
  metadata.json    # {"clip_frame_id", "crop_box_xyxy", "video_frame_height/width", "video_frame_id"}
```

## Pipeline

1. **SAM masks**: center-point prompt on head crops → binary silhouette
2. **MagicPony training**: silhouette loss + RGB loss, learns deformable mesh + camera
3. **UV extraction**: cylindrical projection (u=atan2(z,x), v=y/extent) → canonical texture
4. **Re-ID matching**: compare UV textures via local descriptors or embeddings
