# Proposal: 011-agglo-only-fast-run

**Status**: in-progress
**Created**: 2026-02-22
**Author**: evan

## Hypothesis

Running a reduced-budget salamander configuration (agglomerative-only, lower caps/keypoint budgets) will preserve most clustering quality while reducing runtime.

## Background

Recent salamander sweeps showed `k=200, b=100, mutual=true` as the best retrieval tradeoff. You requested a faster agglomerative-only run.

## Method

### Approach

Run one salamander-only experiment with:

1. Agglomerative clustering only
2. `retrieval.k=200`, `retrieval.b=100`, `mutual_knn=true`
3. Reduced calibration/validation caps and lower local keypoint budgets for speed

### Evaluation

Primary: runtime, ARI, pairwise recall, singleton count.  
Secondary: B-cubed F1 and cluster count.
