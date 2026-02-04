# Proposal: Local Baseline (WhaleSharkID, Local Matcher Column: LG-ALIKED)

**Status**: proposed
**Created**: 2026-01-28
**Author**: evan

## Hypothesis

The LG-ALIKED local column improves accuracy relative to the global-only baseline for WhaleSharkID.

## Background

This isolates the LG-ALIKED column from the local matcher sweep to reduce memory pressure and allow independent scheduling.

## Method

### Approach

Run the WildFusion fusion pipeline with a fixed global priority model and local column configuration:

- **LG-ALIKED**: priority + `aliked-lightglue`

The default priority is `megadescriptor-l-384`; swap to `dinov2-vitl14` to reproduce the DINOv2 row in Table 4.

### Setup

| Component | Details |
|-----------|---------|
| Data | WhaleSharkID, train ratio 0.8, val ratio of test 0.5, bbox enabled |
| Compute | 1 GPU, 8 CPU cores, 64 GB RAM |
| Dependencies | wildfusion_baseline, wildlife-datasets, wildlife-tools |
| Code | `users/evan/src/wildfusion_baseline` (CLI: `python -m wildfusion_baseline fusion ...`) |

### Procedure

1. (Optional) Run `tune-mu` for local matchers.
2. Run this column via `train.sbatch` and capture artifacts.
3. Record metrics and deltas in `results.md`.

### Variables

- **Independent**: local column (LG-ALIKED)
- **Dependent**: top-1 accuracy, ECE
- **Controlled**: priority model, calibration, k, split, seed, bbox flag, mu grid

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Top-1 accuracy | Closed-set retrieval accuracy on test split |
| ECE | Calibration error for similarity scores |

### Baseline

Column None (global-only) from `local/003-ws-local-none`.

### Success Criteria

- **Confirm if**: accuracy improves by >= 1.0 pp over the baseline.
- **Reject if**: gains are < 1.0 pp or inconsistent across local columns.

## Limitations

- Single seed run.
- Shortlisting budget B=300 may affect local-only comparisons.
