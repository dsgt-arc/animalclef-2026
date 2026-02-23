# Proposal: 003-budget-sweep

**Status**: proposed
**Created**: 2026-02-22
**Author**: evan

## Hypothesis

Top-`B` shortlist budget strongly controls ARI and cluster fragmentation: very low `B` over-fragments clusters, moderate `B` improves ARI, and very high `B` has diminishing returns.

## Background

The winner-style pipeline uses global retrieval to shortlist local matching candidates.  
In this codebase, `retrieval.b` sets that shortlist size and directly changes local pair coverage, runtime, and merge behavior.

## Method

### Approach

Sweep `retrieval.b` across:

- `5`
- `10`
- `20`
- `50`
- `100`
- `300`

All other settings are fixed to the multi-channel weighted-fusion configuration, with `retrieval.k=300` so `b=300` is feasible without clipping.

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Compute | 1 GPU, 8 CPU cores, SLURM array (6 tasks) |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/retrieval.py`, `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch`.
2. Collect `diagnostics.json` and `clusters.csv` for each budget.
3. Compare ARI, singleton counts, and runtime trends.

### Variables

- **Independent**: `retrieval.b`
- **Dependent**: per-dataset ARI, pairwise F1, singleton rate, runtime
- **Controlled**: descriptors/matchers, fusion method, preprocessing, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | validation clustering agreement |
| Pairwise Recall / F1 | merge coverage and edge quality |
| #Clusters / #Singletons | over-segmentation proxy |
| Runtime | cost of added local pair scoring |

### Baseline

`b=50` in this sweep.

### Success Criteria

- **Confirm if**: a stable budget region emerges with strong ARI and acceptable runtime.
- **Reject if**: ARI is flat/noisy across budgets with no clear operating point.

## Limitations

- High budgets (especially `b=300`) may exceed overnight runtime depending on queue load and dataset branch.
- Validation ARI is not available for `TexasHornedLizards`.
