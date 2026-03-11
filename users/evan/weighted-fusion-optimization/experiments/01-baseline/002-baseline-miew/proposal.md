# Proposal: 002-baseline-miew-a0

**Status**: proposed
**Created**: 2026-03-01
**Author**: evan

## Hypothesis

An embedding-only MIEW baseline with the same A0 graph/clustering protocol should outperform MegaDescriptor-only for salamanders while keeping the same runtime profile class.

## Method

### Approach

Run the same A0 baseline as experiment `001`, changing only the global embedding model:

1. raw preprocessing
2. MIEW embedding only
3. mutual kNN candidate graph (`k=50`)
4. thresholded connected components
5. tune only threshold `t` using inner CV

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped CV with nested tuning |
| Compute | 1 GPU job |
| Code | `src/animalclef_pipeline/embed`, `shortlist`, `cluster/components` |
| Config | `experiments/01-baseline/002-baseline-miew/config.yaml` |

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

## Success Criteria

- Baseline completes reproducibly with full diagnostics and submission output.
- Directly comparable to MegaDescriptor baseline with identical non-embedding settings.
