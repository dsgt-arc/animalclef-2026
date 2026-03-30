# Results: 004-salamander-a0-wildfusion-ladder

**Status**: `pending`
**Date Completed**: TBD
**Author**: Codex
**Decision Impact**: rigorous Salamander raw-A0 matcher, calibration, and fusion ladder; no working-knowledge change until reviewed artifacts exist

## Summary

This experiment pack has been materialized but not launched in this task.

`SAL-16` is now complete and selected `k300_b300` as the downstream raw-A0 shortlist branch (`ari_selected=0.2917` vs `0.2266` for `k050_b050`). This pack should now be treated as a `k300_b300`-first ladder, with `k050_b050` retained only for historical comparison.

The repository now supports:

- the Salamander raw-A0 WildFusion-style config ladder
- one-channel wildlife-tools and Kornia ARI runs from fixed raw-A0 bases
- `kornia_disk_lg` as the first repo-native `kornia + LightGlue` channel
- default materialization on the reviewed winning raw-A0 shortlist branch `k300_b300`
- a `submit_selected_phase.sbatch` launcher that materializes and submits exact selected run names with the correct runner

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace raw A0 anchor: [001-baseline-megadescriptor/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md)
- Branch selector: [003-salamander-a0-local-budget-bootstrap/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md)

## Key Metrics

### Primary Metric

| Scope | ARI | Delta vs raw A0 | Notes |
|------|-----|------------------|-------|
| pending | TBD | TBD | fill after runs finish |

### Secondary Metrics

| Scope | Pairwise F1 | BCubed F1 | Other | Notes |
|------|-------------|-----------|-------|-------|
| pending | TBD | TBD | pair-benchmark, cluster profile, runtime | fill after runs finish |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/configs/*.yaml` plus materialized generated configs |
| Output dir | `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/` |
| Job ID(s) | not launched in this task |
| Dataset scope | `SalamanderID2025` |
| Split strategy / fold | `identity_group_kfold`, outer fold `0` for discovery |
| Seed | `42` |

## Artifact Validity Checks

- Log health: pending
- Partial-dataset caveat: no
- Reused outputs or stale artifacts: none created in this task
- Trust level: materialization, code wiring, and tests were verified locally; conclusions still require completed runs

## Pipeline QA

- `kornia_disk_lg` is now a supported validated channel name.
- `powell_linear` still requires `agglo`; this pack forces that in finalist fusion materialization.
- the config materializer now defaults `--budget-branch` to the completed `SAL-16` winner `selected -> k300_b300`
- No jobs were submitted in this task.

## Knowledge Update

- Working-knowledge change required: no
- If no: this task added runnable infrastructure and code support only
