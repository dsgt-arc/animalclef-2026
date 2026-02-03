# Proposal: Local Baseline (WhaleSharkID, Local Matcher Column: None)

**Status**: proposed
**Created**: 2026-01-28
**Author**: evan

## Hypothesis

The global-only baseline (None) provides a strong reference point for WhaleSharkID and remains competitive with local matchers.

## Background

This isolates the None column from the local matcher sweep to reduce memory pressure and allow independent scheduling.

## Method

### Approach

Run the WildFusion fusion pipeline with a fixed global priority model and local column configuration:

- **None**: calibrated list = priority only (global-only)

The default priority is `megadescriptor-l-384`; swap to `dinov2-vitl14` to reproduce the DINOv2 row in Table 4.

### Setup

| Component | Details |
|-----------|---------|
| Data | WhaleSharkID, train ratio 0.8, val ratio of test 0.5, bbox enabled |
| Compute | 1 GPU, 8 CPU cores, 64 GB RAM |
| Dependencies | wildfusion_baseline, wildlife-datasets, wildlife-tools |
| Code | `users/evan/src/wildfusion_baseline` (CLI: `python -m wildfusion_baseline fusion ...`) |

### Procedure

1. Run this column via `train.sbatch` and capture artifacts.
2. Record metrics and deltas in `results.md`.

### Variables

- **Independent**: local column (None)
- **Dependent**: top-1 accuracy, ECE
- **Controlled**: priority model, calibration, k, split, seed, bbox flag, mu grid

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Top-1 accuracy | Closed-set retrieval accuracy on test split |
| ECE | Calibration error for similarity scores |

### Baseline

N/A (this is the global-only baseline).

### Success Criteria

- Establish baseline metrics for comparison.

## Limitations

- Single seed run.
- Shortlisting budget B=300 may affect local-only comparisons.
