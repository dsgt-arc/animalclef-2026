# Proposal: Global Baseline (WhaleSharkID, DINOv2-ViT-B/14 Pooling Sweep)

**Status**: proposed
**Created**: 2026-01-22
**Author**: evan

## Hypothesis

Token pooling choices for DINOv2-ViT-B/14 (token source + reduction) will change accuracy and calibration on WhaleSharkID, and some pooling configurations will outperform the default auto pooling.

## Background

The WildFusion baseline supports token pooling for DINOv2 models. We want a systematic sweep over pooling options, with and without bbox cropping, to identify the strongest global-only configuration.

## Method

### Approach

Run the k-NN baseline with DINOv2-ViT-B/14 and cosine similarity, isotonic calibration, k=1, and sweep token pooling settings plus `--use-bbox` false/true.

Pooling sweep:

- Token sources: `auto`, `cls`, `patch`, `all`
- Token reductions: `avg`, `max`, `avgmax`, `first` (for non-auto sources)

### Setup

| Component | Details |
|-----------|---------|
| Data | WhaleSharkID, train ratio 0.8, val ratio of test 0.5 |
| Compute | 1 GPU, 8 CPU cores, 32 GB RAM |
| Dependencies | wildfusion_baseline, wildlife-datasets, wildlife-tools |
| Code | `users/evan/src/wildfusion_baseline` (CLI: `python -m wildfusion_baseline knn ...`) |

### Procedure

1. Run the token pooling sweep for non-bbox and bbox variants via `train.sbatch`.
2. Save results + timing JSONs to `artifacts/`.
3. Record metrics in `results.md`.

### Variables

- **Independent**: token source, token reduction, bbox flag
- **Dependent**: top-1 accuracy, ECE
- **Controlled**: extractor, similarity, calibration, k, split, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Top-1 accuracy | Closed-set retrieval accuracy on test split |
| ECE | Calibration error for similarity scores |

### Baseline

Use the `auto/auto` pooling run as the internal baseline for DINOv2-ViT-B/14.

### Success Criteria

- **Confirm if**: a pooling configuration improves accuracy vs `auto/auto` by >= 1 point.
- **Reject if**: no pooling configuration improves accuracy or results are unstable across bbox modes.

## Limitations

- Single seed run.
- Pooling sweep limited to supported token sources (no reg tokens for DINOv2 base).
