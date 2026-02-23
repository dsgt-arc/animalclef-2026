# Proposal: 005-retrieval-graph-sweep

**Status**: proposed
**Created**: 2026-02-21
**Author**: evan

## Hypothesis

SeaTurtle clustering quality may still be limited by retrieval-graph coverage. Increasing shortlist and neighborhood coverage (`b`, `k`, and non-mutual graph construction) should improve pairwise recall and reduce singleton clusters.

## Background

The `002-b-sweep` results showed a clear quality/runtime tradeoff: larger `b` improves recall but increases cost. This follow-up tests higher graph coverage knobs in a controlled way.

## Method

### Approach

Sweep retrieval graph settings while keeping the baseline sea turtle stack fixed:

- fusion: `powell_linear`
- local channels: wildlife-tools + Kornia
- RANSAC collector: disabled
- calibration/validation caps: SeaTurtle mirrored caps (`420/600`)

### Sweep Settings

1. `b050-k200-mutual`
2. `b100-k200-mutual`
3. `b150-k200-mutual`
4. `b100-k300-mutual`
5. `b100-k300-union` (`mutual_knn=false`)

## Evaluation

Primary: ARI, pairwise recall, singleton count.

Secondary: runtime and local pair volume (`pair_counts.test_local_pairs`).

## Success Criteria

- **Confirm if**: at least one setting improves recall/singleton rate without collapsing ARI.
- **Reject if**: all higher-coverage settings hurt ARI or are too expensive.
