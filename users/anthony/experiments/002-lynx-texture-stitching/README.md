# 002-lynx-texture-stitching

Map lynxes onto Fauna 3D and create stitched composite textures for individual re-identification.

## Setup

```bash
# Install dependencies
cd users/anthony/experiments/002-lynx-texture-stitching
uv sync

# Verify environment
uv run pytest tests/test_env.py tests/test_fauna_import.py -v
```

## Quick Start

```bash
# 1. Prepare CzechLynx data for Fauna
uv run lynx-prepare --dataset czechlynx --output artifacts/prepared/

# 2. Run Fauna inference on prepared images
uv run lynx-inference --input artifacts/prepared/ --output artifacts/fauna_outputs/

# 3. Extract UV textures from Fauna outputs
uv run lynx-extract-uv --input artifacts/fauna_outputs/ --output artifacts/uv_textures/

# 4. Stitch textures for each individual
uv run lynx-stitch --input artifacts/uv_textures/ --output artifacts/composite_textures/

# Or run full pipeline
uv run lynx-pipeline --config config.yaml
```

## SLURM Jobs

```bash
# Phase 1: Inference (GPU required)
sbatch jobs/phase1_inference.sbatch

# Phase 2: Stitching
sbatch jobs/phase2_stitching.sbatch
```

## Pipeline Overview

1. **Data Preparation**: Convert CzechLynx images to Fauna format (256x256 RGB + mask)
2. **Fauna Inference**: Extract 3D mesh, pose, and texture from each image
3. **UV Extraction**: Project image colors onto UV texture space
4. **Texture Stitching**: Combine multiple views per individual into composite texture

## Artifacts

- `artifacts/prepared/` - Images prepared for Fauna (resized, masked)
- `artifacts/fauna_outputs/` - Per-image mesh, pose, and texture predictions
- `artifacts/uv_textures/` - Per-image UV texture projections
- `artifacts/composite_textures/` - Per-individual stitched texture atlases
