# Change: Prototype Unsupervised Pelage Pattern Unwrapping

## Why

We want to implement and validate the UV mapping technique from [Algasov et al. 2025](https://arxiv.org/abs/2506.15369) to normalize animal pelage patterns into a canonical 2D space. This removes geometric distortions caused by pose and viewpoint, potentially improving re-identification accuracy.

Reproducing published results on the SealID dataset validates our implementation before applying it to AnimalCLEF species.

## What Changes

- Add experiment `users/anthony/experiments/001-unwrapping/` with:
  - Surface normal extraction using Metric3Dv2 (via `vendor/Metric3D`)
  - Animal segmentation masks (either from SealID dataset or SAM/GroundingDINO)
  - UV mapping MLP with Fourier positional encoding and isometry loss
  - Delaunay triangulation + barycentric interpolation for texture unwrapping
  - Evaluation pipeline comparing original vs unwrapped features using LightGlue + DISK
- Download and integrate the SealID dataset
- Reproduce baseline vs unwrapped mAP numbers from the paper

## Impact

- Affected specs: None (new experiment in user workspace)
- Affected code: Creates new experiment directory only
- Data dependencies: SealID dataset download (~1GB), Metric3Dv2 weights

## Success Metric

Reproduce the paper's DISK result: **mAP from 12.7% to 15.4%** (improvement of ~2.7 mAP / +5.4% Top-1 accuracy) on SealID test split.
