# Results: 015-alpha-query-expansion-shortlist-audit

**Status**: `pending`
**Date Completed**: pending
**Author**: Codex
**Decision Impact**: pending first run

## Summary

Pending. This experiment is materialized to test whether experiment-local α-query expansion improves shortlist recall on the current best retrieval branch for each species before any `src/` change is considered.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace shortlist baselines: [008-global-backbone-shortlist-coverage-audit/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md), [009-dual-global-combination-shortlist-audit/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- Previous best-known for target species/stage: Salamander raw `miewid-msv3`, Lynx `miewid-msv3 + crop_black + hflip`, SeaTurtle dual `similarity_fuse`

## Key Metrics

### Primary Metric

Primary metric here is one-way same-ID shortlist pair recall at the requested `B` budgets because this is a retrieval-only shortlist audit.

### Secondary Metrics

Track mutual same-ID shortlist recall, `mAP@B`, expanded-query rate, and runtime.

## Reproducibility

- Config path(s): pending first run
- Output dir(s): pending first run
- Registry path: none; custom retrieval-only audit
- Job ID(s): pending first run
- Dataset scope: pending first run
- Split strategy / fold: pending first run
- Seed: `42`
- Runtime: pending first run

## Artifact Validity Checks

- Log health: pending first run
- Partial-dataset caveat: pending first run
- Submission / summary integrity: pending first run
- Reused outputs or stale artifacts: pending first run
- Status contract integrity: pending first run
- Trust level: pending first run

## Pipeline QA

- Config / output consistency: pending first run
- Evaluation protocol issues: retrieval-only audit; no ARI claim should be made directly from these outputs
- Implementation concerns: pending first run
- Error summary: pending first run

## Analysis

Pending first run.

## Knowledge Update

- Working-knowledge change required: no
- Why not: no reviewed αQE run is complete yet

## Artifacts

| Type | Location |
|------|----------|
| Config(s) | [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/configs) |
| Audit script | [scripts/run_alphaqe_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/scripts/run_alphaqe_shortlist_audit.py) |
| Launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/train.sbatch) |
| Outputs | [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/artifacts) |

## Next Steps

- Launch the current best retrieval branch for each species with baseline plus αQE variants.
- Compare one-way and mutual `R@B` deltas at `B=300, 500, 1000, 1500`.
- If SeaTurtle or threshold-gated Lynx / Salamander show a meaningful lift, materialize a downstream ARI follow-up rather than promoting αQE into `src/` directly.
