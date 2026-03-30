# Proposal: 004-retrieval-graph-to-clustering-handoff-check

**Status**: proposed
**Created**: 2026-03-11
**Author**: evan

## Hypothesis

Once the retrieval graph is reasonably tuned, a paired raw-vs-reranked backend comparison across connected components, HDBSCAN, and Leiden will show whether k-reciprocal/Jaccard reranking improves ARI and whether the remaining bottleneck is mostly in graph construction or in graph-to-cluster conversion.

## Background

This experiment intentionally sits at the boundary between retrieval and clustering. It is small by design:

- use one fixed graph setting
- use one fixed rerank setting
- compare only three clustering backends
- interpret the result as a routing decision for later work

If reranking helps immediately on the same backend, keep investing in `04-retrieval-graph`. If HDBSCAN or Leiden wins immediately even after reranking, effort should move into `08-clustering`.

## Method

### Approach

Run three clustering backends on paired raw and reranked retrieval graphs:

- connected components
- HDBSCAN
- Leiden
- with a raw control and a reranked variant for each backend

### Setup

| Component | Details |
|-----------|---------|
| Data | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`; grouped CV with nested tuning |
| Compute | 1 GPU SLURM array job with 6 tasks |
| Code | `src/animalclef_pipeline/shortlist/rerank.py`, `src/animalclef_pipeline/cluster/components.py`, `src/animalclef_pipeline/cluster/hdbscan.py`, `src/animalclef_pipeline/cluster/leiden.py` |
| Configs | raw controls plus paired reranked variants for each backend |

### Procedure

1. Start from the `001` carry-forward graph control: `k=20`, `b=20`, `mutual_knn=true`.
2. Keep preprocessing, global embeddings, local matching, calibration, and fusion fixed.
3. Compare raw graph construction against reranked graph construction with `k1=20`, `k2=6`, `lambda_value=0.3`.
4. Compare only clustering backends with narrow backend-specific grids.
5. If later work adds species-routed retrieval overrides, rerun this handoff check on the completed `002` controls before treating it as final.

### Variables

- **Independent**: clustering backend, rerank on/off, and the fixed rerank parameterization
- **Dependent**: `ari_selected`, pairwise F1, BCubed F1, largest-cluster share, singleton rate
- **Controlled**: raw preprocessing, MegaDescriptor, `001` carry-forward `k=20` mutual graph, no local matching, no calibration, equal-average fusion

## Evaluation

### Success Criteria

- Determine whether reranking improves ARI on the same backend and fixed graph regime.
- Determine whether a different clustering backend beats connected components under raw and reranked graph construction.
- Produce a clear routing decision:
  - move next into `08-clustering`, or
  - keep work concentrated in `04-retrieval-graph`

## Limitations

- This rerun aligns the scaffold with the completed `001` carry-forward control. It still does not implement full species-routed retrieval overrides from `002`.
- The rerank parameterization is fixed here to keep `004` a handoff experiment rather than a rerank sweep.
- Texas remains diagnostic only and should not override the decision on labeled datasets.
- The Leiden arm requires the optional `igraph` dependency present in the runtime environment; without it, only the components and HDBSCAN controls are immediately runnable.
