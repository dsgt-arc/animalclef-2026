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

# Training
sbatch jobs/run-train.sbatch                    # v1 smoke test
sbatch jobs/run-train-constrained.sbatch        # v3 constrained ellipsoid
sbatch jobs/run-train-dome.sbatch               # v4 quarter-dome
sbatch jobs/run-train-orient.sbatch             # v5 vanilla MagicPony + orientation

# Super-resolution preprocessing (array job, 16 GPU tasks)
sbatch jobs/run-sr-turtles.sbatch
# After completion, merge manifests:
#   head -1 artifacts/sr-turtles/manifest_chunk00.csv > artifacts/sr-turtles/manifest.csv
#   tail -q -n+2 artifacts/sr-turtles/manifest_chunk*.csv >> artifacts/sr-turtles/manifest.csv

# Rendering / evaluation (GPU, ~10 min)
sbatch jobs/run-script.sbatch scripts/render_v5_gallery.py
```

## Data

### SeaTurtleID2022
- **Images are already head crops** — no head detection needed
- Train: ~7,240 images, 438 identities, organized as `train/{identity}/{image}.JPG`
- Test: 500 images, flat directory
- Sizes: 16px–2000px (median ~200px), 70.6% of train under 256px
- Species: all loggerhead turtles
- Orientations: left (29%), right (25%), topleft (16%), topright (17%), top (10%)
- Location: `~/scratch/animalclef-2026/data/animal-clef-2026/images/SeaTurtleID2022/`

### Super-Resolved Images
- DRCT-L x4, multi-pass (up to 3x) until shorter side >= 256px
- Location: `~/scratch/animalclef-2026/artifacts/sr-turtles/{split}/{identity}/{file}.png`
- Only sub-256px images are SR'd; larger images used as-is from originals
- Manifest: `~/scratch/animalclef-2026/artifacts/sr-turtles/manifest.csv`

### MagicPony ImageDataset Format
Each sample is a directory with:
```
sample_dir/
  rgb.png          # 256×256 RGB
  mask.png         # 256×256 binary silhouette (from SAM)
  metadata.json    # {"clip_frame_id", "crop_box_xyxy", "video_frame_height/width", "video_frame_id"}
```

## Pipeline

1. **Super-resolution** (optional): DRCT-L x4 multi-pass on sub-256px images
2. **SAM masks**: center-point prompt on head crops → binary silhouette
3. **MagicPony training**: silhouette loss + RGB loss, learns deformable mesh + camera
4. **UV extraction**: cylindrical projection (u=atan2(z,x), v=y/extent) → canonical texture
5. **Re-ID matching**: compare UV textures via local descriptors or embeddings

## Model Versions

| Version | Shape | Pose | Status |
|---------|-------|------|--------|
| v1 | Free-form SDF | Unsupervised | Blob (no silhouette signal from tight crops) |
| v3 | Constrained ellipsoid (9 params) | Unsupervised | Good shape, distorted projection (full ellipsoid wastes 75% surface) |
| v4 | Quarter-dome (5 params) | Unsupervised | Too rigid for real head variation |
| v5 | Free-form SDF | Orientation-supervised | Good poses (96-99% SAM overlap), blocky shape (black padding artifact) |
| v6 | Free-form SDF | Orientation-supervised | Planned: unpadded SR data, no black bars |

## Storage

- **Code/configs**: project storage (this repo)
- **Bulk data/artifacts**: scratch (`~/scratch/animalclef-2026/`)
  - Original images: `data/animal-clef-2026/images/SeaTurtleID2022/`
  - SR images: `artifacts/sr-turtles/`
  - Padded MagicPony data: experiment `artifacts/magicpony-data-padded/`
- **Model checkpoints**: experiment `artifacts/models/` (project storage, small files)
