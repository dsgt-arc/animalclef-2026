# Results: 004-salamander-a0-score-mode-calibration-route-decision

**Status**: `valid`
**Date Completed**: 2026-03-18
**Author**: Codex
**Decision Impact**: grouped 5-fold CV closes the single-channel route question; the Salamander wildlife-tools route should use raw counts plus `platt`, and `wt_disk_lg` is the strongest reviewed single-channel control

## Summary

All four grouped-CV confirmation jobs completed successfully and the route decision is now closed.

Grouped-CV ranking:

1. `wt_disk_lg` `matches + platt`: mean `ARI 0.3831`
2. `wt_aliked_lg` `matches + platt`: mean `ARI 0.3257`
3. `wt_disk_lg` `match_ratio + platt`: mean `ARI 0.2693`
4. `wt_aliked_lg` `match_ratio + platt`: mean `ARI 0.2606`

This confirms the earlier fold-0 signal rather than reversing it:

- `platt` is the right calibrator for this track
- raw counts beat `match_ratio` for both `ALIKED` and `DISK`
- `DISK` is the strongest reviewed single-channel Salamander wildlife matcher on the raw-A0 branch

## Comparison

### Relevant controls

- Host / workspace A0 baseline:
  - [001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor)
  - fold-0 `ARI 0.1870`
- Previous raw-A0 wildlife control:
  - [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder)
  - `wt_aliked_lg` `match_ratio + none`
  - fold-0 `ARI 0.2917`
- Previous best trustworthy broader Salamander stack:
  - [001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point)
  - grouped 5-fold mean `ARI 0.3141`
- Negative raw-count control:
  - [003-salamander-a0-wildlife-paper-faithful-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder)
  - `matches + none`
  - fold-0 `ARI 0.0000`

### Fold-0 discovery route matrix

| Channel | Route | Job | ARI | Pairwise F1 | BCubed F1 | Decision note |
|------|-------|-----|-----|-------------|-----------|---------------|
| `wt_aliked_lg` | `matches + platt` | `28348` | `0.4624` | `0.4746` | `0.7002` | best single-fold discovery result |
| `wt_aliked_lg` | `match_ratio + platt` | `28349` | `0.4278` | `0.4407` | `0.6895` | strong, but behind raw |
| `wt_aliked_lg` | `match_ratio + isotonic` | `28347` | `0.3454` | `0.3718` | `0.6593` | positive but clearly weaker |
| `wt_aliked_lg` | `matches + isotonic` | `28350` | `0.2660` | `0.2807` | `0.6014` | rescued collapse, but not competitive |

### Grouped 5-fold confirmation matrix

| Channel | Route | Job | Mean ARI | Std ARI | Mean Pairwise F1 | Mean BCubed F1 | Decision note |
|------|-------|-----|---------|--------|------------------|----------------|---------------|
| `wt_disk_lg` | `matches + platt` | `28356` | `0.3831` | `0.0891` | `0.3948` | `0.6287` | best single-channel grouped-CV result |
| `wt_aliked_lg` | `matches + platt` | `28358` | `0.3257` | `0.1172` | `0.3362` | `0.6013` | above prior trusted Salamander best `0.3141` |
| `wt_disk_lg` | `match_ratio + platt` | `28357` | `0.2693` | `0.0734` | `0.2805` | `0.5742` | raw beats ratio cleanly |
| `wt_aliked_lg` | `match_ratio + platt` | `28354` | `0.2606` | `0.1376` | `0.2696` | `0.5730` | raw beats ratio cleanly |

## Artifact Health

- All four grouped-CV runs wrote `cv_summary.json`, `_status/final.json`, and `_status/done.ok`.
- All four launcher `_status/final.json` files report success.
- Each grouped-CV bundle contains all five fold-level `_status/final.json` files.
- The species-only partial-submission warning is expected and does not invalidate the result.
- No missing-artifact or crash signal remains in the finalized grouped-CV set.

## Reproducibility

- Experiment path: [004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision)
- Grouped-CV output root: [artifacts/cross_val/k300_b300/ari_wt](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/artifacts/cross_val/k300_b300/ari_wt)
- Dataset: `SalamanderID2025`
- Split: grouped 5-fold CV, seeds `42` / `59`
- Jobs:
  - `28354` `wt_aliked_lg` `match_ratio + platt`
  - `28356` `wt_disk_lg` `matches + platt`
  - `28357` `wt_disk_lg` `match_ratio + platt`
  - `28358` `wt_aliked_lg` `matches + platt`

## Decision

- Use `matches + platt` as the single-channel Salamander wildlife route.
- Use `wt_disk_lg` `matches + platt` as the new single-channel control.
- Drop `match_ratio + platt` from this narrow wildlife route-decision track.
- Do not spend more time on `isotonic` here unless a later code/path change invalidates the current calibration behavior.

## Next Steps

1. Treat [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision) as the next decision layer.
2. Compare the completed `SAL-21` raw `equal_average` result against the still-running ratio and `powell_linear` variants before choosing the multichannel default.
3. Keep Kornia as a separate challenger track; do not let unresolved `kornia_disk_lg` implementation failures block the wildlife route decision.

## Knowledge Update Note

- This result is strong enough to promote the route claim into [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) as supported knowledge.
- It is not the overall current-best Salamander config anymore once the completed `SAL-21` multichannel result is considered, but it does establish the correct single-channel raw-A0 control.
