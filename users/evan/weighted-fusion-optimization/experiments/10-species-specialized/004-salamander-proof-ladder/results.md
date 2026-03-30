# Results: 004-salamander-proof-ladder

**Status**: `pending`
**Date Completed**: YYYY-MM-DD
**Author**: Codex
**Decision Impact**: `rerun`

## Summary

This folder is an organizational pack for Salamander-only grouped-CV reruns. It pins the reviewed ladder and nearby branch challengers into one species-specialized surface, but it does not create any new metric result until the runs are submitted and reviewed.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`
- Previous best-known for target species/stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/results.md), `SAL-08` `le448-kp1536` mean `ari_selected=0.3141`

## Key Metrics

### Primary Metric

| Scope | ARI | Delta vs main compare target | Notes |
|------|-----|-------------------------------|-------|
| `proof_ladder` | pending | pending | waiting for reruns |
| `full_audit` | pending | pending | waiting for reruns |

### Secondary Metrics

| Scope | Pairwise F1 | BCubed F1 | Other | Notes |
|------|-------------|-----------|-------|-------|
| `proof_ladder` | pending | pending | pending | waiting for reruns |
| `full_audit` | pending | pending | pending | waiting for reruns |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `configs/*.yaml` in this folder |
| Output dir | `artifacts/<manifest>/<run-name>/` |
| Registry path | pending |
| Job ID(s) | pending |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, 5-fold grouped CV |
| Seed | `42` |
| Runtime | pending |

## Artifact Validity Checks

- Log health: pending
- Partial-dataset caveat: Salamander-only reruns by design
- Submission / summary integrity: pending
- Reused outputs or stale artifacts: pending
- Status contract integrity: pending
- Trust level: do not use for decisions until the reruns are reviewed

## Pipeline QA

- Config/registry consistency: pending
- Evaluation protocol issues: pending
- Implementation concerns: none from pack creation itself
- Error summary: none

## Analysis

The pack is intended to reduce operational ambiguity, not to replace the original experiment folders as the source of truth for historical results. Once reruns are complete, this file should summarize whether the proof ladder reproduces the current Salamander story and whether any of the broader branch checks deserve promotion or formal invalidation.

## Knowledge Update

- Working-knowledge change required: no
- If no: this is a workflow pack, not a reviewed result

## Artifacts

| Type | Location |
|------|----------|
| Config(s) | [configs](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder/configs) |
| Summary | `artifacts/<manifest>/<run-name>/cv_summary.json` |
| Status bundle | `artifacts/<manifest>/<run-name>/_status/` |
| Logs | `slurm-*.out`, `slurm-*.err` in this folder |
| Registry | pending |
| Other | [manifests](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder/manifests) |

## Next Steps

- Run `proof_ladder` first.
- Review the four rung outputs against the historical audit note.
- Run `full_audit` only after the proof ladder is confirmed or if you need the branch-by-branch story.
