# Proposal: 003-k-reciprocal-jaccard-rerank

**Status**: proposed
**Created**: 2026-03-11
**Author**: evan

## Hypothesis

Applying k-reciprocal/Jaccard reranking to the global similarity matrix before kNN graph construction will improve graph purity without requiring supervised labels, yielding fewer false bridge edges than raw similarity alone and improving downstream ARI.

## Background

The first two retrieval-graph sweeps stay within existing pipeline controls. This experiment is the first planned code-adding retrieval experiment and is motivated by the re-identification literature:

- reciprocal neighbors are more trustworthy than one-way nearest neighbors
- Jaccard-style reranking can suppress unstable edges
- the method is unsupervised and fits the current global-only stage

Target reference:
- Zhong et al., "Re-Ranking Person Re-Identification with k-Reciprocal Encoding", CVPR 2017

## Method

### Approach

Compare raw similarity graph construction against reranked similarity graph construction, keeping the same downstream graph and clustering path.

### Setup

| Component | Details |
|-----------|---------|
| Data | labeled datasets routed to the `002` winners: Lynx `k=10, mutual_knn=true`; Salamander `k=50, mutual_knn=false`; SeaTurtle `k=30, mutual_knn=false` |
| Compute | 1 GPU SLURM array job with 3 tasks |
| Code insertion point | rerank the similarity matrix after global embeddings are computed and before `build_knn_from_similarity(...)` is called |
| Planned configs | `configs/raw-sim-control.yaml`, `configs/rerank-k1-20-k2-6-lambda-03.yaml`, `configs/rerank-k1-30-k2-6-lambda-03.yaml` |

### Procedure

1. Use the best per-species retrieval controls from `002` as the raw baselines.
2. Compare raw similarity against at least two k-reciprocal/Jaccard parameterizations.
3. Evaluate graph diagnostics and downstream clustering metrics side by side.
4. Re-run with a species-routed graph if `002` later shows the labeled datasets should not share the `001` control.

### Variables

- **Independent**: rerank method and parameters (`k1`, `k2`, `lambda_value`)
- **Dependent**: `ari_selected`, pairwise F1/recall, cross-identity edge rate, bridge-risk rate, largest-cluster share, singleton rate
- **Controlled**: global embedding backbone, preprocessing, local matching, calibration, fusion, clustering backend

## Evaluation

### Planned Config Contract

This experiment defines the future retrieval config extension:

```yaml
retrieval:
  k: 20
  b: 20
  mutual_knn: true
  rerank:
    method: "none"  # {"none", "k_reciprocal_jaccard"}
    k1: 20
    k2: 6
    lambda_value: 0.3
```

### Success Criteria

- At least one reranked setting improves graph diagnostics and downstream ARI relative to the raw-sim control.
- The experiment can determine whether reranking belongs in `04-retrieval-graph` or should be deferred behind other work.

## Limitations

- This experiment now uses the species-routed carry-forward controls selected from `002`.
