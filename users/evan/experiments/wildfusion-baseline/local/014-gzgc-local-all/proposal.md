# Proposal: Local Baseline (GZGC, Local Matcher Column: all, no LoFTR)

**Status**: proposed
**Created**: 2026-01-28
**Author**: evan

## Hypothesis

Combining LightGlue local matchers (no LoFTR) improves accuracy relative to the global-only baseline for GZGC.

## Background

This isolates the all-local column from the local matcher sweep to reduce memory pressure and allow independent scheduling.

## Method

### Approach

Run the WildFusion fusion pipeline with a fixed global priority model and local column configuration:

- **all-lightglue**: priority + `superpoint-lightglue,disk-lightglue,aliked-lightglue`

The default priority is `megadescriptor-l-384`; swap to `dinov2-vitl14` to reproduce the DINOv2 row in Table 4.

### Setup

| Component | Details |
|-----------|---------|
| Data | GiraffeZebraID (GZGC), train ratio 0.8, val ratio of test 0.5, bbox enabled |
| Compute | 1 GPU, 8 CPU cores, 64 GB RAM |
| Dependencies | wildfusion_baseline, wildlife-datasets, wildlife-tools |
| Code | `users/evan/src/wildfusion_baseline` (CLI: `python -m wildfusion_baseline fusion ...`) |

### Procedure

1. (Optional) Run `tune-mu` for local matchers.
2. Run this column via `train.sbatch` and capture artifacts.
3. Record metrics and deltas in `results.md`.

### Variables

- **Independent**: local column (all-lightglue, no LoFTR)
- **Dependent**: top-1 accuracy, ECE
- **Controlled**: priority model, calibration, k, split, seed, bbox flag, mu grid

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Top-1 accuracy | Closed-set retrieval accuracy on test split |
| ECE | Calibration error for similarity scores |

### Baseline

Column None (global-only) from `local/009-gzgc-local-none`.

### Success Criteria

- **Confirm if**: accuracy improves by >= 1.0 pp over the baseline.
- **Reject if**: gains are < 1.0 pp or inconsistent across local columns.

## Limitations

- Single seed run.
- Shortlisting budget B=300 may affect local-only comparisons.
- Batch size halved due to OOM
- LoFTR excluded to keep runtime within walltime; this evaluates LightGlue-only locals.
