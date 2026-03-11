# Proposal: 001-baseline-megadescriptor-a0

**Status**: proposed
**Created**: 2026-03-01
**Author**: evan

## Hypothesis

An embedding-only MegaDescriptor baseline with mutual-kNN graph construction and connected-components threshold tuning should provide a stable all-dataset lower bound for the current AnimalCLEF 2026 clustering pipeline.

## Method

### Approach

Run a strict A0 baseline:

1. raw preprocessing
2. MegaDescriptor embedding only
3. mutual kNN candidate graph (`k=50`)
4. thresholded connected components
5. tune only threshold `t` using inner CV

### Setup

| Component | Details |
|-----------|---------|
| Data | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`; grouped CV with nested tuning |
| Compute | 1 GPU job |
| Code | `src/animalclef_pipeline/embed/`, `src/animalclef_pipeline/shortlist/`, `src/animalclef_pipeline/cluster/components.py` |
| Config | `experiments/01-baseline/001-baseline-megadescriptor/config.yaml` |

### Variables

- **Independent**: connected-components threshold `t`
- **Dependent**: ARI, pairwise F1/recall, singleton rate
- **Controlled**: no local matching, no calibration, `k=50` mutual graph

## Evaluation

- `ari_selected`
- `pairwise_f1`
- `pairwise_recall`
- `pred_singleton_rate`
- `pred_n_clusters`
- submission integrity for the full benchmark test union

## Success Criteria

- Baseline completes reproducibly with full diagnostics and submission output.
- Threshold tuning chooses a non-degenerate cluster solution (not all singletons / not one giant cluster).
