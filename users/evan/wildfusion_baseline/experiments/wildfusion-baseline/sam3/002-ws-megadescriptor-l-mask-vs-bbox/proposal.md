# Proposal: SAM3 Masked vs BBox Crops (WhaleSharkID, MegaDescriptor-L-384)

**Status**: proposed
**Created**: 2026-02-04
**Author**: evan

## Hypothesis

Applying SAM3 masks to bbox-cropped WhaleSharkID images will improve top-1 accuracy over bbox-only crops for the MegaDescriptor-L-384 k-NN baseline. The mask-crop variant may recover signal lost in hard masking by removing the black background.

## Background

BBox cropping already improves WhaleSharkID accuracy. This experiment isolates the added value of SAM3 segmentation by comparing bbox-only crops to bbox-cropped masks that zero the background.

## Method

### Approach

Run the k-NN baseline with MegaDescriptor-L-384 and isotonic calibration on WhaleSharkID. Compare three variants:

- BBox-only crops (`--use-bbox`, no SAM3 mask)
- BBox crops + SAM3 mask (`--use-bbox --mask-source sam3 --mask-mode mask --mask-prompt auto`)
- BBox crops + SAM3 mask-crop (`--use-bbox --mask-source sam3 --mask-mode mask-crop --mask-prompt auto`)

### Setup

| Component | Details |
|-----------|---------|
| Data | WhaleSharkID (alias: whaleshark), bbox enabled |
| Compute | 1 GPU, 8 CPU cores, 32 GB RAM |
| Dependencies | wildfusion_baseline, SAM3 masks precomputed |
| Code | `users/evan/wildfusion_baseline` (CLI: `python -m wildfusion_baseline knn ...`) |

### Procedure

1. Ensure SAM3 masks exist at `~/scratch/animalclef/processed/whalesharkid/masks/sam3/auto/bbox/`.
2. Run `train.sbatch` to execute all variants.
3. Record metrics in `results.md`.

### Variables

- **Independent**: mask source (none vs sam3), mask mode (mask vs mask-crop)
- **Dependent**: top-1 accuracy, ECE, runtime
- **Controlled**: dataset, bbox, extractor, similarity, calibration, k, split, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Top-1 accuracy | Closed-set retrieval accuracy on test split |
| ECE | Calibration error for similarity scores |
| Total eval wall time (s) | End-to-end evaluation timing |

### Success Criteria

- SAM3-masked bbox crops improve top-1 accuracy over bbox-only crops.
- Calibration does not degrade materially (ECE change within a few points).

## Limitations

- Single seed run.
- Dependent on SAM3 mask quality from the auto prompt.
