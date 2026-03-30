# Results: 002-salamander-a0-wildlife-multichannel-route-decision

**Status**: `valid`
**Date Completed**: 2026-03-18
**Author**: Codex
**Decision Impact**: the route/fusion decision is now closed; use raw counts plus `platt` with `powell_linear` as the default grouped-CV Salamander multichannel control

## Summary

All four grouped-CV comparison jobs finished successfully.

Final ranking:

| Route | Fusion | Job | Mean ARI Selected | Std ARI | Mean ARI Agglo | Mean Pairwise F1 | Mean BCubed F1 | Decision note |
|------|--------|-----|-------------------|--------|----------------|------------------|----------------|---------------|
| `matches + platt` | `powell_linear` | `28364` | `0.4586` | `0.0633` | `0.4941` | `0.4723` | `0.6664` | overall winner; new Salamander grouped-CV leader |
| `match_ratio + platt` | `powell_linear` | `28362` | `0.4299` | `0.0902` | `0.4209` | `0.4407` | `0.6585` | best ratio branch, but still behind raw `powell_linear` |
| `matches + platt` | `equal_average` | `28363` | `0.4039` | `0.1033` | `0.4232` | `0.4168` | `0.6419` | strong runner-up; previously reviewed partial leader |
| `match_ratio + platt` | `equal_average` | `28361` | `0.3526` | `0.0756` | `0.2745` | `0.3634` | `0.6185` | clear loser of the four-way matrix |

This closes both open questions from the partial review:

- `powell_linear` helps on this multichannel Salamander branch.
- raw counts stay ahead of `match_ratio` even after moving to the core-4 fused stack.

## Comparison

- Previous best trustworthy Salamander 5-fold result:
  - [001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point)
  - mean `ARI 0.3141`
- Best reviewed single-channel grouped-CV wildlife control:
  - [004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision)
  - `wt_disk_lg + matches + platt`
  - mean `ARI 0.3831`

The winning `28364` run beats both:

- `+0.0755` over the best single-channel grouped-CV wildlife control
- `+0.1445` over the previous best reviewed Salamander 5-fold result
- `+0.0548` over the raw `equal_average` core-4 runner-up
- `+0.0287` over the best ratio-based multichannel variant

## Artifact Health

- All four launcher roots have `_status/final.json` with `state=succeeded` and `_status/done.ok`.
- All four variants contain all five fold subdirectories with fold-level `_status/final.json`.
- The two raw-count variants (`28363`, `28364`) wrote top-level `cv_summary.json`.
- The two ratio variants (`28361`, `28362`) did not write top-level `cv_summary.json`, but they did write complete five-fold `summary.json` trees plus launcher success markers. The grouped means above were aggregated from those fold summaries for review.
- This is a review-bundle mismatch, not a trust problem. The underlying fold artifacts are complete and consistent.

## Reproducibility

- Experiment path: [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision)
- Output root: [artifacts/cross_val/k300_b300/finalist_fusion](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/artifacts/cross_val/k300_b300/finalist_fusion)
- Dataset: `SalamanderID2025`
- Split: grouped 5-fold CV with nested tuning
- Jobs:
  - `28361` `match_ratio + platt + equal_average`
  - `28362` `match_ratio + platt + powell_linear`
  - `28363` `matches + platt + equal_average`
  - `28364` `matches + platt + powell_linear`

## Decision

- Use `matches + platt + powell_linear` as the multichannel Salamander control.
- Keep `matches + platt + equal_average` as the strongest simpler runner-up reference.
- Treat `match_ratio` as closed for this core-4 fusion track unless the score semantics or calibration path change materially.
- Do not broaden the stack with `wt_loftr` until a later run proves it can help this finished winner rather than dilute it.

## Next Steps

1. Use the winning `28364` config as the comparison anchor for any Salamander fusion or ensemble follow-up.
2. Treat [003-salamander-a0-all-matchers-platt](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/003-salamander-a0-all-matchers-platt) as the direct test of whether naive all-channel expansion helps beyond this winner.
3. If fusion work resumes, prefer narrow add-on tests against the winning raw core-4 `powell_linear` stack rather than reopening the full route matrix.

## Knowledge Update Note

- Yes: this completed result should replace the earlier `equal_average` entry in [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) as the current best-known reviewed Salamander configuration.
