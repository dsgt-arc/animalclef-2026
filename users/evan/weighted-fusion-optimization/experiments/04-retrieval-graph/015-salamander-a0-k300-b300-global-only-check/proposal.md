# Proposal: 015-salamander-a0-k300-b300-global-only-check

**Status**: `materialized`
**Created**: 2026-03-26
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: measure how much ARI changes if the raw A0 MegaDescriptor baseline keeps everything fixed except shortlist density, moving from `k=50, b=50` to `k=300, b=300`

## Compare Against

- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md)
- Raw-A0 local shortlist follow-up: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md)

## Fixed Setup

| Component | Setting |
|-----------|---------|
| Species | `SalamanderID2025` |
| Preprocessing | `none` |
| Global model | `megadescriptor-l-384` |
| TTA | off |
| Local matching | disabled |
| Calibration | none |
| Fusion | `equal_average` |
| Clustering | connected components with threshold tuning |

## Variable

| Component | Baseline | Candidate |
|-----------|----------|-----------|
| `retrieval.k` | `50` | `300` |
| `retrieval.b` | `50` | `300` |
| `mutual_knn` | `true` | `true` |

## Success Criterion

- The candidate beats the Salamander row of the workspace A0 baseline on `ari_selected` without relying on any local matcher or preprocessing change.
