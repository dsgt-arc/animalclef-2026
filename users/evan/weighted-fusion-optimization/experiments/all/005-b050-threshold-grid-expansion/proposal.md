# Proposal: 005-b050-threshold-grid-expansion

**Status**: proposed
**Created**: 2026-02-22
**Author**: evan

## Hypothesis

Experiment 001 likely clipped threshold tuning at the lower bound (`0.10`) for some datasets/runs.  
With `retrieval.b=50` fixed, extending and densifying the agglomerative threshold grid below `0.10` should recover better validation ARI (especially Salamander) if the true optimum is lower.

## Background

In experiment 001, several runs reported `agglo_thr=0.10`, which is the minimum of the historical default grid.  
When a selected optimum is on a search boundary, the optimizer may be constrained by the grid rather than the data.

## Method

### Approach

Run an A/B with all non-threshold settings matched to the experiment-001 mixed stack:

1. `b050-grid-default`: historical threshold grid (`0.10..0.90`, 33 points)
2. `b050-grid-comprehensive`: expanded, denser low-end grid (`0.01..0.90`, 56 points)

Both runs keep `retrieval.b=50` and explicitly set `fusion.use_connectivity_in_objective=false` to avoid introducing a second behavioral change relative to experiment 001.

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Retrieval | `k=200`, `b=50`, `mutual_knn=true` |
| Local channels | `wt_superpoint_lg`, `wt_aliked_lg`, `wt_disk_lg`, `kornia_keynet_adalam`, `kornia_disk_adalam` |
| Fusion | `powell_linear`, `use_connectivity_in_objective=false` |
| Compute | 1 GPU, 8 CPU cores, SLURM array (2 tasks), `node01` excluded |
| Code | no `src/` behavior changes; config-only sweep of `clustering.agglo_threshold_grid` |

### Evaluation Metrics

- Primary: per-dataset `val.ari_selected`
- Secondary: `val.pairwise_f1`, `val.pairwise_recall`, `val.bcubed_f1`
- Diagnostics: selected `agglo_threshold` per dataset, boundary-hit indicator, test `#clusters` and `#singletons`

### Success Criteria

- **Confirm** if at least one labeled dataset improves `val.ari_selected` with a selected threshold `< 0.10`.
- **Reject** if selected thresholds stay `>= 0.10` and ARI does not improve meaningfully.

## Limitations

- Denser threshold grids increase Powell objective runtime (more clustering evaluations per objective call).
- `TexasHornedLizards` still has no labeled train split locally, so validation metrics are generally unavailable there.
