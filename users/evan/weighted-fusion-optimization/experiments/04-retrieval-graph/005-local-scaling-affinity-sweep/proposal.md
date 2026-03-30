# Proposal: 005-local-scaling-affinity-sweep

**Status**: proposed
**Created**: 2026-03-12
**Author**: evan

## Hypothesis

Applying local-scaling affinity normalization before KNN graph construction will change which edges survive thresholding, improving graph purity and downstream ARI beyond the fixed raw-similarity graph used in `001`.

## Background

`001-k-mutual-components-sweep` showed that changing `k` and reciprocity alone mostly changed graph density, not the thresholded edge set that actually drives ARI. This is most obvious on `SalamanderID2025`, where retrieval recall and downstream singleton-heavy clustering remained effectively unchanged across the whole sweep.

Local scaling is a natural next retrieval-graph follow-up because it changes affinity geometry instead of only changing graph density. The intent is to make neighborhoods comparable across samples with different local density rather than relying on one raw global similarity regime.

Reference motivation:

- Zelnik-Manor and Perona, "Self-Tuning Spectral Clustering", NeurIPS 2004

## Method

### Approach

Compare the current raw-affinity graph control against local-scaling affinity variants built on the same global embeddings and the same downstream clustering path.

### Setup

| Component | Details |
|-----------|---------|
| Data | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`; grouped CV with nested tuning |
| Compute | 1 GPU SLURM array job with 4 tasks after local-scaling support exists |
| Code insertion point | transform the calibrated global similarity matrix into a locally scaled affinity matrix before `build_knn_from_similarity(...)` |
| Planned configs | `configs/raw-affinity-control.yaml`, `configs/local-scaling-k05.yaml`, `configs/local-scaling-k10.yaml`, `configs/local-scaling-k20.yaml` |

### Procedure

1. Start from the `001` carry-forward graph control: `k=20`, `b=20`, `mutual_knn=true`.
2. Keep preprocessing, global embeddings, local matching, calibration, fusion, and clustering backend fixed.
3. Add local-scaling support at the retrieval stage using a nested `retrieval.affinity` config block.
4. Compare raw affinity against at least three local-scaling neighborhoods.
5. Carry the best affinity regime forward into later retrieval or clustering experiments only if it improves ARI or graph diagnostics on labeled datasets.

### Variables

- **Independent**: affinity method and local-scaling neighborhood size
- **Dependent**: `ari_selected`, pairwise F1/recall, cross-identity edge rate, largest-cluster share, singleton rate
- **Controlled**: MegaDescriptor, raw preprocessing, `k=20`, `b=20`, mutual KNN on, no local matching, no calibration, connected-components clustering

## Evaluation

### Planned Config Contract

This experiment defines the future retrieval affinity extension:

```yaml
retrieval:
  k: 20
  b: 20
  mutual_knn: true
  affinity:
    method: "raw"  # {"raw", "local_scaling"}
    local_scaling_k: 10
```

### Success Criteria

- Local-scaling support is implemented at the retrieval stage with a stable config contract.
- At least one local-scaling setting improves weighted or macro ARI relative to the raw-affinity control.
- `SalamanderID2025` shows either better validation recall or a meaningfully lower singleton rate without unacceptable Lynx graph collapse.

## Limitations

- The current pipeline does not yet implement retrieval affinity transforms beyond raw similarity, so these configs are interface stubs rather than executable controls today.
- Local scaling may help clustering objectives other than connected components more than it helps connected components directly.
- Texas remains diagnostic only and should not override the decision on labeled datasets.
