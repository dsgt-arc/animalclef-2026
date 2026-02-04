# Proposal: Global Baseline (WhaleSharkID, MegaDescriptor-L-384)

**Status**: proposed
**Created**: 2026-01-22
**Author**: evan

## Hypothesis

MegaDescriptor-L-384 with isotonic calibration will be competitive with the WildFusion paper global baseline on WhaleSharkID, and bbox crops will shift accuracy and calibration.

## Background

We need a paper-aligned global baseline for WhaleSharkID with and without bbox cropping as a reference for later fusion runs.

## Method

### Approach

Run the k-NN baseline with MegaDescriptor-L-384 and cosine similarity, isotonic calibration, k=1, and sweep `--use-bbox` false/true on the standard split.

### Setup

| Component | Details |
|-----------|---------|
| Data | WhaleSharkID, train ratio 0.8, val ratio of test 0.5 |
| Compute | 1 GPU, 32 CPU cores, 64 GB RAM |
| Dependencies | wildfusion_baseline, wildlife-datasets, wildlife-tools |
| Code | `users/evan/src/wildfusion_baseline` (CLI: `python -m wildfusion_baseline knn ...`) |

### Procedure

1. Run non-bbox and bbox variants via `train.sbatch`.
2. Save results + timing JSONs to `artifacts/`.
3. Record metrics in `results.md`.

### Variables

- **Independent**: bbox flag (false/true)
- **Dependent**: top-1 accuracy, ECE
- **Controlled**: extractor, similarity, calibration, k, split, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Top-1 accuracy | Closed-set retrieval accuracy on test split |
| ECE | Calibration error for similarity scores |

### Baseline

Paper global baseline uses MegaDescriptor-L-384; compare WhaleSharkID results to the reported global baseline where available.

### Success Criteria

- **Confirm if**: accuracy is within +/- 5 points of the paper baseline for WhaleSharkID.
- **Reject if**: accuracy deviates by more than 5 points without a clear preprocessing explanation.

## Limitations

- Single seed run.
- Dataset split assumed to match paper protocol.
