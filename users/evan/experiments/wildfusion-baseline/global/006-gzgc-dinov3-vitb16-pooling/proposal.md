# Proposal: Global Baseline (GZGC, DINOv3-ViT-B/16 Pooling Sweep)

**Status**: proposed
**Created**: 2026-01-22
**Author**: evan

## Hypothesis

Token pooling choices for DINOv3-ViT-B/16 (including register tokens) will change accuracy and calibration on GZGC, and some pooling configurations will outperform the default auto pooling.

## Background

The WildFusion baseline supports token pooling for DINOv3 models, including register tokens. We want a systematic sweep over pooling options, with and without bbox cropping, to identify the strongest global-only configuration on GZGC.

## Method

### Approach

Run the k-NN baseline with DINOv3-ViT-B/16 and cosine similarity, isotonic calibration, k=1, and sweep token pooling settings plus `--use-bbox` false/true.

Pooling sweep:

- Token sources: `auto`, `cls`, `cls-meanpatch`, `cls-reg`/`prefix`, `cls-reg-meanpatch`/`prefix-meanpatch`, `patch-reg`, `reg`
- `cls-reg` (aka `prefix`) = class + register tokens; `patch-reg` = register + patch tokens.
- Token reductions: `avg`, `max`, `avgmax`, `first` (for non-auto sources)

### Setup

| Component | Details |
|-----------|---------|
| Data | GiraffeZebraID (GZGC), train ratio 0.8, val ratio of test 0.5 |
| Compute | 1 GPU, 32 CPU cores, 64 GB RAM |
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

Use the `auto/auto` pooling run as the internal baseline for DINOv3-ViT-B/16.

### Success Criteria

- **Confirm if**: a pooling configuration improves accuracy vs `auto/auto` by >= 1 point.
- **Reject if**: no pooling configuration improves accuracy or results are unstable across bbox modes.

## Limitations

- Single seed run.
- Pooling sweep limited to supported token sources for DINOv3.
