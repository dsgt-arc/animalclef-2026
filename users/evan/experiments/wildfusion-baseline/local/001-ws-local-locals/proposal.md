# Proposal: Local Baseline (WhaleSharkID, Local Matcher Column Sweep)

**Status**: proposed
**Created**: 2026-01-23
**Author**: evan

## Hypothesis

Local matcher choice materially affects WhaleSharkID accuracy, and combining multiple local matchers (all) improves over any single local matcher. The global-only baseline (column None) remains competitive but can be improved with strong local matchers.

## Background

The WildFusion paper (Table 4) ablates local/global score selection. This experiment reproduces the local column sweep for WhaleSharkID using LightGlue (SuperPoint, DISK, ALIKED) and LoFTR, with the column definitions matching the paper.

## Method

### Approach

Run the WildFusion fusion pipeline with a fixed global priority model and sweep local column configurations:

- **None**: calibrated list = priority only (global-only)
- **LG-DISK**: priority + `disk-lightglue`
- **LG-SP**: priority + `superpoint-lightglue`
- **LG-ALIKED**: priority + `aliked-lightglue`
- **LoFTR**: priority + `loftr`
- **all**: priority + `superpoint-lightglue,disk-lightglue,aliked-lightglue,loftr`

The default priority is `megadescriptor-l-384`; swap to `dinov2-vitl14` to reproduce the DINOv2 row in Table 4.

### Setup

| Component | Details |
|-----------|---------|
| Data | WhaleSharkID, train ratio 0.8, val ratio of test 0.5, bbox enabled |
| Compute | 1 GPU, 32 CPU cores, 64 GB RAM |
| Dependencies | wildfusion_baseline, wildlife-datasets, wildlife-tools |
| Code | `users/evan/src/wildfusion_baseline` (CLI: `python -m wildfusion_baseline fusion ...`) |

### Procedure

1. Run `tune-mu` for local matchers (superpoint/disk/aliked/loftr).
2. Run the local column sweep via `train.sbatch` and capture artifacts.
3. Record metrics and deltas in `results.md`.

### Variables

- **Independent**: local column (None, LG-DISK, LG-SP, LG-ALIKED, LoFTR, all)
- **Dependent**: top-1 accuracy, ECE
- **Controlled**: priority model, calibration, k, split, seed, bbox flag, mu grid

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Top-1 accuracy | Closed-set retrieval accuracy on test split |
| ECE | Calibration error for similarity scores |

### Baseline

Column None (global-only, calibrated list = priority) is the internal baseline.

### Success Criteria

- **Confirm if**: best local column improves accuracy by >= 1.0 pp over the baseline.
- **Reject if**: gains are < 1.0 pp or inconsistent across local columns.

## Limitations

- Single seed run.
- Shortlisting budget B=300 may affect local-only comparisons.
