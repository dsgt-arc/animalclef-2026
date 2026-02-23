# Proposal: 010-alpha-cap-and-restarts

**Status**: proposed
**Created**: 2026-02-23
**Author**: evan

## Hypothesis

Because Lynx and Salamander hit the fusion alpha ceiling in the b300 baseline, raising `fusion.alpha_max` from `0.95` to `1.0` should allow better local/global blending. Increasing Powell restarts may further improve optimization stability.

## Background

Observed in baseline diagnostics:

- `experiments/all/003-budget-sweep/artifacts/b300/summary.json` shows alpha saturation for multiple datasets.
- Current default cap is `alpha_max=0.95` in `src/animalclef_pipeline/config.py`.

Requested follow-up:

- `fusion.alpha_max=1.0`
- optional `fusion.num_restarts=8`

## Method

### Approach

Run a strict A/B/C comparison with baseline retrieval/model settings fixed (`k=300`, `b=300`, same channels).

### Sweep Settings

1. `alpha095-r2-control` (baseline cap/control)
2. `alpha100-r2`
3. `alpha100-r8`

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Compute | 1 GPU, 8 CPU cores, 48 GB RAM, SLURM array of 3 jobs |
| Dependencies | `scipy` Powell optimizer, `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/fusion.py`, `src/animalclef_pipeline/config.py`, `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch`.
2. Compare per-dataset ARI and resulting `alpha` values.
3. Check whether `alpha` remains near the upper bound and whether higher restarts improve stability.

### Variables

- **Independent**: `fusion.alpha_max`, `fusion.num_restarts`
- **Dependent**: ARI/F1, selected alpha, weights, runtime
- **Controlled**: retrieval settings, local/global channels, preprocessing, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI (`val.ari_selected`) | validation clustering agreement |
| selected `alpha` | learned global/local mix |
| local channel weights | optimizer behavior |
| runtime (s) | optimization cost |

### Baseline

`alpha095-r2-control` (equivalent cap/restart policy to b300 baseline behavior).

### Success Criteria

- **Confirm if**: `alpha100-r2` or `alpha100-r8` increases macro ARI vs control.
- **Secondary confirm if**: `alpha100-r8` improves or stabilizes results over `alpha100-r2`.

## Limitations

- Higher restarts increase runtime.
- Improvements may be dataset-specific rather than global.
