# Proposal: 001-seaturtle-only

**Status**: proposed
**Created**: 2026-02-20
**Author**: evan

## Hypothesis

Running the full default pipeline only on `SeaTurtleID2022` should give stable calibration and threshold tuning while reducing total runtime versus all-dataset runs.

## Background

This experiment isolates the sea turtle subset, which has higher volume and generally more stable calibration signal than identity-sparse subsets.

## Method

### Approach

Use the template pipeline with sea turtle-only data selection, and temporarily disable the RANSAC collector (`local.use_ransac_collector=false`) for channel stability.

### Setup

| Component | Details |
|-----------|---------|
| Data | `AnimalCLEF2026`, `SeaTurtleID2022` only |
| Compute | 1 GPU, 8 CPU cores, 4h walltime |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch`.
2. Monitor logs in `artifacts/slurm-*.out`.
3. Collect metrics from `artifacts/SeaTurtleID2022/diagnostics.json`.

### Variables

- **Independent**: dataset selection (`SeaTurtleID2022` only)
- **Dependent**: ARI, pairwise F1, B-cubed F1, selected backend/threshold
- **Controlled**: model/channel/fusion/calibration defaults

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | clustering agreement on validation split |
| Pairwise F1 | edge-level clustering quality |
| B-cubed F1 | clustering quality accounting for cluster assignments |

### Baseline

`000-template` run settings, but across all datasets.

### Success Criteria

- **Confirm if**: run completes and produces `diagnostics.json` + `submission.csv` with sane validation metrics.
- **Reject if**: run fails or calibration/validation is skipped unexpectedly.

## Limitations

- Long-tail identities and viewpoint variation can still make calibration noisy.
- Results are not directly comparable to full multi-dataset submissions.
