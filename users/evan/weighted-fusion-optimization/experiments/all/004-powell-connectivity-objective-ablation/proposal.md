# Proposal: 004-powell-connectivity-objective-ablation

**Status**: proposed  
**Created**: 2026-02-22  
**Author**: evan

## Hypothesis

Using validation-graph connectivity inside Powell fusion optimization (`fusion.use_connectivity_in_objective=true`) improves validation ARI relative to the prior unconstrained objective (`false`) under otherwise identical settings.

## Background

Current clustering inference is connectivity-constrained (`AgglomerativeClustering(..., connectivity=val/test KNN graph)`), but historical Powell objective tuning used unconstrained threshold tuning internally. This experiment isolates the effect of objective alignment.

## Method

### Approach

Run two matched configs on `SalamanderID2025` only:

1. `baseline-no-connectivity`: `fusion.use_connectivity_in_objective: false`
2. `connectivity-aware`: `fusion.use_connectivity_in_objective: true`

Everything else is held constant (same local channels, retrieval settings, sampling caps, and seed), with only `fusion.use_connectivity_in_objective` changed.

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, `data.datasets: [SalamanderID2025]` |
| Sampling caps | `calib_max_total=180`, `val_max_total=220` (reduced for fast A/B turnaround) |
| Retrieval | `k=100`, `b=20`, `mutual_knn=true` |
| Local channels | wildlife-tools `wt_superpoint_lg`, `wt_aliked_lg`, `wt_disk_lg` (Kornia disabled for runtime) |
| Compute | 1 GPU, 8 CPU cores, array size 2 |
| Code | `src/animalclef_pipeline/fusion.py`, `src/animalclef_pipeline/main.py`, `src/animalclef_pipeline/config.py` |

### Evaluation Metrics

- `val.ari_selected` (primary)
- `val.pairwise_f1`, `val.pairwise_recall`
- test cluster fragmentation (`#clusters`, `#singletons`, singleton ratio)
- learned fusion weights + `alpha`

## Success Criteria

- **Confirm** if `connectivity-aware` improves `SalamanderID2025 val.ari_selected` vs baseline.
- **Secondary**: maintain or improve pairwise recall without extreme runtime regression.

## Limitations

- This ablation is Salamander-only with reduced sampling budgets for fast turnaround; confirmatory full-scale runs should follow if gains are observed.
