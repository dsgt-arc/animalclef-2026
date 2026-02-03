## ADDED Requirements

### Requirement: Pelage Pattern Unwrapping Experiment

The experiment SHALL implement the UV mapping pipeline from "Unsupervised Pelage Pattern Unwrapping for Animal Re-identification" (Algasov et al. 2025) to validate the technique on the SealID dataset.

#### Scenario: Surface normal extraction

- **WHEN** given a seal image from the SealID dataset
- **THEN** the system extracts surface normals using Metric3Dv2
- **AND** normals are estimated on the full image (preserving context)
- **AND** normals are cached as .npy files for reuse

#### Scenario: UV mapping training

- **WHEN** given pixel coordinates, surface normals, and a segmentation mask
- **THEN** the UV mapping MLP is trained self-supervised for 400 epochs (100 pretrain + 300 main)
- **AND** the loss function enforces isometry between 3D surface and UV space
- **AND** partial derivative clipping handles singularities at body part boundaries

#### Scenario: Texture unwrapping

- **WHEN** the UV mapping network is trained
- **THEN** the system generates an unwrapped texture using Delaunay triangulation
- **AND** colors are interpolated using barycentric coordinates
- **AND** the output is a rectangular texture image

#### Scenario: Reproduce paper results

- **WHEN** evaluating LightGlue + DISK on SealID test split
- **THEN** original images achieve approximately 12.7% mAP (baseline)
- **AND** unwrapped textures achieve approximately 15.4% mAP
- **AND** Top-1 accuracy improves by approximately 5.4%

### Requirement: Package Structure and Execution

The experiment SHALL be organized as a uv-managed Python package with SLURM sbatch execution.

#### Scenario: Package initialization

- **WHEN** setting up the experiment
- **THEN** a `pyproject.toml` is created with all dependencies (torch, wildlife-datasets, wildlife-tools, scipy, etc.)
- **AND** the package is importable as `unwrapping`

#### Scenario: SLURM job execution

- **WHEN** running GPU workloads (normal extraction, training, evaluation)
- **THEN** jobs are submitted via `sbatch jobs/<job>.sbatch`
- **AND** job scripts set `UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv` (local NVMe, not home disk)
- **AND** job scripts set `UV_LINK_MODE=copy` to avoid hardlink failures between filesystems
- **AND** job scripts set `HF_HOME=~/scratch/animalclef-2026/.cache/huggingface` for model caches
- **AND** `uv sync` is called within the sbatch script (not from login node)
- **AND** outputs are written to `~/scratch/animalclef-2026/` or `artifacts/` with SLURM job ID in filenames

### Requirement: SealID Dataset Integration

The experiment SHALL use the official SealID dataset via `wildlife_datasets` with its standard evaluation protocol.

#### Scenario: Dataset loading via wildlife-datasets

- **WHEN** setting up the experiment
- **THEN** the SealID dataset is loaded via `wildlife_datasets.datasets.SealID`
- **AND** images and masks are accessed via `dataset[idx]` with `img_load='full_mask'`
- **AND** gallery/query splits are read from `dataset.df['original_split_reid']`

#### Scenario: Evaluation via wildlife-tools

- **WHEN** computing re-identification metrics
- **THEN** features are extracted via `wildlife_tools.features.DiskExtractor`
- **AND** matching uses `wildlife_tools.similarity.MatchLightGlue`
- **AND** mAP is computed via `wildlife_datasets.metrics.mean_average_precision`
