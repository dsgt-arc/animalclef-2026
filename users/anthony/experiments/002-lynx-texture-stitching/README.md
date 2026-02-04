# 002-lynx-texture-stitching

Map lynxes onto Fauna 3D and create stitched composite textures for individual re-identification.

## Dataset: CzechLynx

Downloaded from Kaggle (`picekl/czechlynx`) to `~/scratch/animalclef-2026/data/czechlynx/`.

### Real Images

| Metric | Value |
|--------|-------|
| Total images | 39,760 |
| Unique individuals | 319 |
| Date range | 2006-01-02 to 2025-10-12 |
| Sources | 3 (foe_carpaths, snpa, foe_bohemia) |
| Locations | 86 |

**Images per source:**

| Source | Images | Individuals |
|--------|--------|-------------|
| foe_carpaths | 17,997 | 95 |
| snpa | 14,941 | 169 |
| foe_bohemia | 6,822 | 102 |

**Images per individual distribution:**

| min | p25 | median | p75 | max | mean |
|-----|-----|--------|-----|-----|------|
| 4 | 14 | 36 | 108 | 3,245 | 124.6 |

**Train/test split (geo_aware):** 21,763 train / 17,997 test

### Synthetic Images

| Metric | Value |
|--------|-------|
| Total images | 40,000 |
| Unique individuals | 299 |

### Schema

Key columns for our pipeline:
- `unique_name` - lynx identity (e.g., "lynx_296")
- `path` - relative image path
- `mask` - RLE-encoded segmentation mask
- `pose` - 20 keypoints (eyes, ears, paws, joints, etc.)

To use with wildlife-datasets, rename `unique_name` → `identity`.

### Download

```bash
# Requires Kaggle credentials (~/.kaggle/kaggle.json)
sbatch jobs/download_czechlynx.sbatch
```

### Test Subset

`data/test_subset.csv` contains 150 images (50 per individual) for pipeline testing:

| Individual | Images | Encounters | Locations | Notes |
|------------|--------|------------|-----------|-------|
| lynx_041 | 50 | 50 | 12 | 2 sources, color + IR |
| lynx_260 | 50 | 50 | 7 | High view diversity |
| lynx_278 | 50 | 50 | 8 | Most images overall |

Challenges in test set:
- Color vs infrared (night vision) images
- Diverse poses: frontal, side, walking, standing
- Varied lighting: day, night, snow
- Partial body views

## Setup

```bash
# Install dependencies
cd users/anthony/experiments/002-lynx-texture-stitching
uv sync

# Verify environment (CPU only)
uv run pytest tests/ -v --ignore=tests/test_fauna_import.py

# Full test suite with Fauna (requires GPU)
sbatch jobs/run_tests.sbatch --fauna
```

## Test Status

**All 66 tests passing** (as of 2026-02-04)

| Test Module | Tests | Status |
|-------------|-------|--------|
| test_env.py | 13 | Pass |
| test_czechlynx.py | 9 | Pass |
| test_blender.py | 10 | Pass |
| test_quality.py | 10 | Pass |
| test_visibility.py | 10 | Pass |
| test_fauna_import.py | 14 | Pass (GPU) |

### Key Infrastructure Fixes

- **Hydra config loading**: Use `hydra.compose()` instead of `OmegaConf.load()` to resolve Fauna config defaults
- **Working directory**: Load Fauna model from `vendor/3DAnimals/` for tets data access
- **PyTorch 2.6+ compatibility**: Use `weights_only=False` for legacy checkpoint loading
- **CzechLynx data path**: Data located at `~/scratch/animalclef-2026/data/czechlynx/`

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
