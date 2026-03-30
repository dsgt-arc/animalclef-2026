# Proposal: 016-salamander-autoresearch-shortlist-ari-check

**Status**: `materialized`
**Created**: 2026-03-26
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: measure how much the active autoresearch Salamander shortlist improves downstream clustering ARI when evaluated against the exact weighted-fusion `001-baseline-megadescriptor` Salamander validation protocol

## Compare Against

- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md)
- Active shortlist source: [strategy.py](/mnt/beegfs/projects/esmit61/autoresearch-worktrees/salamander/shortlist/strategy.py)
- Active shortlist note: [exp-0001-salamander-species-specific-shortlist-restart.md](/mnt/beegfs/projects/esmit61/autoresearch-worktrees/salamander/research/notes/experiments/exp-0001-salamander-species-specific-shortlist-restart.md)

## Fixed Setup

| Component | Setting |
|-----------|---------|
| Dataset | `SalamanderID2025` |
| Baseline split | weighted-fusion `001-baseline-megadescriptor` |
| Nested tuning | identical to `001` (`fit=145`, `eval=62` when reproduced) |
| Clustering backend | connected components with the baseline threshold grid |
| Local matching | disabled |
| Calibration | none |

## Variable

| Component | Baseline `001` | Candidate `016` |
|-----------|-----------------|-----------------|
| Similarity source | raw MegaDescriptor global similarity | active autoresearch Salamander shortlist |
| Shortlist budget | `k=50`, `b=50` | agent shortlist budget `300`, effective `206` on the 207-image validation pool |
| Graph weights | global descriptor scores | simple symmetric shortlist rank affinity |

## Success Criterion

- The candidate beats the Salamander row of `001-baseline-megadescriptor` on `ari_selected` under the same nested validation protocol.
