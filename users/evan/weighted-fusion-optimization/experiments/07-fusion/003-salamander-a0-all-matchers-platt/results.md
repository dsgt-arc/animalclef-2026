# Results: 003-salamander-a0-all-matchers-platt

**Status**: `valid`
**Date Completed**: 2026-03-18
**Author**: Codex
**Decision Impact**: the naive all-channel stack is a negative result; do not promote it over the narrower raw core-4 Salamander winner

## Summary

This grouped-CV run completed successfully and answers the intended question cleanly.

Adding all five wildlife-tools channels plus all five Kornia channels on top of the reviewed raw-count `platt` route hurts Salamander ARI rather than helping it. The completed all-matchers run reaches grouped 5-fold mean `ari_selected=0.3490`, which is comfortably below both finished `SAL-21` raw core-4 controls.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor) Salamander `ari_selected=0.1870`
- Current winning multichannel control:
  - [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision)
  - raw core-4 `matches + platt + powell_linear`
  - grouped 5-fold mean `ari_selected=0.4586`
- Strong raw core-4 runner-up:
  - same experiment, raw core-4 `matches + platt + equal_average`
  - grouped 5-fold mean `ari_selected=0.4039`

## Key Metrics

### Primary Metric

| Scope | Mean ARI Selected | Std ARI | Delta vs current winner | Notes |
|------|-------------------|--------|-------------------------|-------|
| Raw core-4 `matches + platt + powell_linear` | `0.4586` | `0.0633` | `0.0000` | Current reviewed Salamander leader |
| Raw core-4 `matches + platt + equal_average` | `0.4039` | `0.1033` | `-0.0548` | Strong runner-up |
| All-matchers candidate | `0.3490` | `0.1163` | `-0.1096` | Negative result; broader stack diluted the stronger core |

### Secondary Metrics

| Scope | Mean ARI Agglo | Mean Pairwise F1 | Mean BCubed F1 | Notes |
|------|----------------|------------------|----------------|-------|
| Raw core-4 `powell_linear` | `0.4941` | `0.4723` | `0.6664` | Winning control |
| Raw core-4 `equal_average` | `0.4232` | `0.4168` | `0.6419` | Strong runner-up |
| All-matchers candidate | `0.3185` | `0.3644` | `0.6163` | Worse on every tracked metric |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `experiments/07-fusion/003-salamander-a0-all-matchers-platt/config.yaml` |
| Output dir | `experiments/07-fusion/003-salamander-a0-all-matchers-platt/artifacts/cross_val` |
| Registry path | `experiments/07-fusion/003-salamander-a0-all-matchers-platt/artifacts/cross_val/experiment_registry.jsonl` |
| Job ID(s) | `28413` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | grouped 5-fold CV with nested tuning |
| Seed | `42` |
| Runtime | `27823s` total across five folds from `cv_summary.json` |

## Artifact Validity Checks

- `cv_summary.json` is present and complete.
- The launcher root has `_status/final.json` with `state=succeeded` and `_status/done.ok`.
- All five fold directories contain `_status/final.json`.
- No crash or missing-artifact signal appears in the finalized run tree.
- As expected for Salamander-only review work, this is not a final-submission artifact.

## Pipeline QA

- The interpretation is robust because this was a clean negative result, not a failure-to-run result.
- The broader stack intentionally included previously weak channels, so the regression is plausible rather than suspicious.
- This run uses `clustering.method=agglo`, while the current winning core-4 route uses `powell_linear` fusion plus the reviewed grouped-CV stack from `SAL-21`. That comparison is still fair for the intended question: does naive channel broadening beat the reviewed control? It does not.

## Decision

- Do not promote the all-matchers stack.
- Keep the current Salamander default on the narrower raw core-4 wildlife stack from `SAL-21`.
- If future follow-up is desired, test narrow Kornia add-ons against the `SAL-21` winner rather than averaging every available local channel together.

## Knowledge Update

- Working-knowledge change required: no
- Why not: this is a reviewed negative result that confirms the current best-known Salamander control should stay narrow

## Artifacts

| Type | Location |
|------|----------|
| Config | [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/003-salamander-a0-all-matchers-platt/config.yaml) |
| CV summary | [cv_summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/003-salamander-a0-all-matchers-platt/artifacts/cross_val/cv_summary.json) |
| Status bundle | [_status](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/003-salamander-a0-all-matchers-platt/artifacts/cross_val/_status) |
| Logs | `experiments/07-fusion/003-salamander-a0-all-matchers-platt/slurm-28413.out`, `slurm-28413.err` |
| Registry | [experiment_registry.jsonl](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/003-salamander-a0-all-matchers-platt/artifacts/cross_val/experiment_registry.jsonl) |

## Next Steps

1. Use the finished `SAL-21` raw core-4 `powell_linear` winner as the Salamander comparison anchor.
2. If fusion work continues, test one narrow extension at a time against that anchor.
3. Do not reopen naive all-channel equal-weight fusion unless the underlying channel set changes materially.
