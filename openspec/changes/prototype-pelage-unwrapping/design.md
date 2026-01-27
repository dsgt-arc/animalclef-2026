## Context

The paper "Unsupervised Pelage Pattern Unwrapping for Animal Re-identification" demonstrates a self-supervised method to flatten 3D fur patterns onto a canonical 2D UV plane. This normalizes pose variations, improving feature matching for re-ID.

**Key insight**: Surface normals capture local 3D geometry. An MLP learns to map (x, y, normal) to (u, v) coordinates while preserving isometry (distances on 3D surface = distances in UV space).

## Goals / Non-Goals

**Goals:**
- Reproduce DISK mAP 12.7% → 15.4% on SealID
- Validate end-to-end pipeline: normals → UV mapping → unwrapped texture → feature matching
- Understand computational requirements for potential AnimalCLEF integration

**Non-Goals:**
- Training a segmentation model (use provided masks or off-the-shelf models)
- Modifying Metric3Dv2 architecture
- Beating state-of-the-art on SealID (just reproducing published results)

## Decisions

### 1. Surface Normal Estimation

**Decision**: Use Metric3Dv2 ViT-Small via `vendor/Metric3D/hubconf.py`

**Rationale**:
- Paper uses Metric3Dv2
- Already available in vendor/
- ViT-Small balances quality vs compute (paper doesn't specify which variant)
- Normals estimated on **full image** (not masked) to preserve context

### 2. Dataset Loading via wildlife-datasets

**Decision**: Use `wildlife_datasets.datasets.SealID` class

**Rationale**:
- SealID is fully supported in `vendor/wildlife-datasets`
- Provides standardized API: `SealID(root, img_load='full_mask')` applies masks automatically
- Includes DataFrame with `identity`, `path`, `original_split_reid` (gallery/query)
- Handles segmentation masks from fine-tuned Mask R-CNN
- Avoids manual data organization

```python
from wildlife_datasets.datasets import SealID
dataset = SealID('data/SealID', img_load='full_mask')
# dataset.df has columns: image_id, path, identity, original_split_reid
```

### 3. UV Mapping Network Architecture

**Decision**: Implement from paper description

```
Input: (x, y, nx, ny, nz) -> 5 dims
Fourier Positional Encoding -> ~L frequencies -> higher dim
6x Dense layers with ReLU
Output: (u, v) -> 2 dims
```

**Key implementation details**:
- Fourier encoding: `[sin(2^k * pi * x), cos(2^k * pi * x)]` for k=0..L-1
- 6 dense layers (paper mentions "reduced from original")
- Partial derivative clipping for singularity handling

### 4. Loss Function (Isometry Constraint)

**Decision**: Implement as described in [Jafarian et al.] with modifications

The loss encourages:
- Local distances on 3D surface ≈ corresponding distances in UV space
- Smooth mapping (gradient regularization)
- Partial derivative clipping to handle singularities at body part boundaries

### 5. Texture Unwrapping

**Decision**: Delaunay triangulation + barycentric interpolation

```python
# Pseudocode
uv_coords = model(pixel_coords, normals)  # Per-pixel UV
triangulation = Delaunay(uv_coords[masked_pixels])
unwrapped_texture = interpolate_colors(triangulation, colors)
```

### 6. Feature Matching via wildlife-tools

**Decision**: Use `wildlife_tools` for LightGlue + DISK matching and evaluation

**Rationale**:
- `wildlife_tools.features.DiskExtractor` provides DISK feature extraction
- `wildlife_tools.similarity.MatchLightGlue` handles matching
- `wildlife_datasets.metrics.mean_average_precision` computes mAP
- Already integrated in project (see `users/evan/inference.py`)
- DISK shows largest relative improvement (12.7% → 15.4%, +5.4% Top-1)

```python
from wildlife_tools.features import DiskExtractor
from wildlife_tools.similarity import MatchLightGlue
from wildlife_datasets.metrics import mean_average_precision

extractor = DiskExtractor(device='cuda', max_num_keypoints=512)
matcher = MatchLightGlue(features='disk', device='cuda')
```

## Risks / Trade-offs

| Risk | Mitigation |
|------|------------|
| Metric3Dv2 normals differ from paper's specific checkpoint | Qualitatively compare normal visualizations; try ViT-Large if needed |
| Isometry loss implementation details unclear | Refer to Jafarian et al. original paper; iterate on loss terms |
| SealID evaluation protocol mismatch | Follow official SealID protocol (gallery/query split, mAP computation) |
| GPU memory constraints on cluster | Use ViT-Small; batch processing for normal estimation |

## Package Structure & Execution

### 7. Package Management with uv

**Decision**: Create a uv-managed Python package in `users/anthony/experiments/001-unwrapping/`

**Rationale**:
- Reproducible dependency management via `pyproject.toml` + `uv.lock`
- Easy environment setup: `uv sync`
- Clean separation from other experiments
- Follows project conventions (see `users/anthony/experiments/000-template/`)

**Structure**:
```
users/anthony/experiments/001-unwrapping/
├── pyproject.toml           # Package definition + dependencies
├── src/
│   └── unwrapping/          # Main package
│       ├── __init__.py
│       ├── normals.py       # Metric3Dv2 wrapper
│       ├── uv_network.py    # MLP + Fourier encoding
│       ├── unwrap.py        # Delaunay + barycentric interpolation
│       └── evaluate.py      # Feature matching + metrics
├── scripts/
│   ├── extract_normals.py   # CLI: batch normal extraction
│   ├── train_uv.py          # CLI: train UV mapping per image
│   └── evaluate.py          # CLI: run evaluation
├── jobs/                    # SLURM job scripts
│   ├── extract_normals.sbatch
│   ├── train_uv.sbatch
│   └── evaluate.sbatch
├── config.yaml              # Experiment configuration
├── proposal.md              # Experiment proposal
└── artifacts/               # Outputs (logs, checkpoints, results)
```

### 8. Execution via SLURM sbatch

**Decision**: Use sbatch as the primary execution mechanism for all GPU workloads

**Rationale**:
- Consistent with cluster workflow conventions
- Enables batch processing of long-running jobs
- Provides job accounting and resource management
- Reference: `birdclef-2026/user/anthony/experiments/001-encoder-benchmark/sbatch/run-lora-finetune.sbatch`

**Environment Setup** (critical for PACE cluster):
```bash
# Home disk is limited to 20GB - use scratch for venv and caches
scratch_dir=$(realpath ~/scratch/animalclef-2026)

# Put venv on local NVMe during job execution for faster package loading
export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv

# Use copy mode to avoid hardlink failures between scratch and tmpdir filesystems
export UV_LINK_MODE=copy

# Set HuggingFace/model caches to scratch
export HF_HOME=$scratch_dir/.cache/huggingface
```

**Job Scripts** (in `jobs/`):
```bash
# extract_normals.sbatch - Extract surface normals (1 GPU)
# train_uv.sbatch - Train UV mapping network (1 GPU)
# evaluate.sbatch - Run evaluation pipeline (1 GPU)
```

**Usage Pattern**:
```bash
cd users/anthony/experiments/001-unwrapping
sbatch jobs/extract_normals.sbatch    # Submit normal extraction job
sbatch jobs/train_uv.sbatch           # Submit training job
sbatch jobs/evaluate.sbatch           # Submit evaluation job
```

Note: `uv sync` is called within each sbatch script with the appropriate environment variables set, not from the login node.

## Open Questions

1. What Fourier encoding frequency count (L) to use? Paper doesn't specify; try L=10 (common in NeRF literature)
2. Exact partial derivative clipping threshold? Will need to tune
3. Should UV mapping be per-image or batch-trained across dataset? Paper implies per-image (self-supervised on single images)
