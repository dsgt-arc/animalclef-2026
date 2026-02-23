# Proposal: 006-keypoint-sweep

**Status**: proposed
**Created**: 2026-02-21
**Author**: evan

## Hypothesis

Increasing keypoint budgets will improve local match recall and reduce over-segmentation for sea turtles, at the cost of runtime.

## Background

Current defaults (`local_max_kp=1024`, `kornia_max_kp=2048`) may under-sample difficult pattern matches. This sweep tests whether more keypoints improve clustering quality.

## Method

### Sweep Settings

1. `kp1024-k2048-baseline`
2. `kp1536-k3072-mid`
3. `kp2048-k4096-high`
4. `kp1024-k4096-korniahigh`

All runs keep:

- retrieval `k=200`, `b=50`, `mutual_knn=true`
- fusion `powell_linear`
- RANSAC collector disabled

## Evaluation

Primary: ARI, pairwise recall, singleton count.

Secondary: runtime and channel-weight stability.
