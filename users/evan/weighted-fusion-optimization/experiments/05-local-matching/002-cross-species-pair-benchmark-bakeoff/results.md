# Results: 002-cross-species-pair-benchmark-bakeoff

**Status**: `pending`
**Date Completed**: TBD
**Author**: Codex
**Decision Impact**: diagnostic gate for `MAT-02`; no ARI default changes until grouped-CV promotion exists

## Summary

This experiment has been materialized but not launched in this task. The run surface, comparison tooling, and failure checks are ready so the first submission can focus on accurate single-channel pair benchmarking instead of debugging configs or artifact shape mismatches mid-queue.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baselines:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md)

## Key Metrics

### Primary Metric

| Scope | PR-AUC | Delta vs main compare target | Notes |
|------|--------|-------------------------------|-------|
| pending | TBD | TBD | fill after runs finish |

### Secondary Metrics

| Scope | ROC-AUC | Runtime per pair | Other | Notes |
|------|---------|------------------|-------|-------|
| pending | TBD | TBD | finite-score rate, score separation | fill after runs finish |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs/*.yaml` plus materialized generated configs |
| Output dir | `experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/artifacts/` |
| Registry path | pair-benchmark outputs only; no standard run registry entry expected |
| Job ID(s) | not launched in this task |
| Dataset scope | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022` |
| Split strategy / fold | `identity_group_kfold`, outer fold `0` |
| Seed | `42` |
| Runtime | pending |

## Artifact Validity Checks

- Log health: pending
- Partial-dataset caveat: no
- Submission / summary integrity: pair-benchmark outputs should include `pair_benchmark_summary.json`, per-dataset metrics, and `pair_benchmark.npz`
- Reused outputs or stale artifacts: no run outputs were created in this task
- Status contract integrity: launchers write `_status/` bundles per variant
- Trust level: launch surface and validation checks were reviewed locally; experiment conclusions still require completed runs

## Pipeline QA

- Config/registry consistency: materialized configs are pinned inside this experiment folder and validated locally before launch
- Evaluation protocol issues: pair benchmark is shortlist-based and should not be over-read as ARI evidence
- Implementation concerns: `wt_loftr` remains a restricted path; exact runtime reporting depends on keeping one local channel per run
- Error summary: none in materialization or local smoke tests

## Analysis

Pending run completion.

## Knowledge Update

- Working-knowledge change required: no
- If no: `MAT-01` is a pruning stage and does not by itself establish current best-known ARI settings

## Artifacts

| Type | Location |
|------|----------|
| Config(s) | [configs](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs) |
| Generated configs | [artifacts/generated_configs](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/artifacts/generated_configs) |
| Comparison outputs | [artifacts/comparisons](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/artifacts/comparisons) |
| Logs | experiment-local SLURM outputs after launch |
| Status bundle | variant-local `_status/` after launch |
| Other | [launchers](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff) |

## Next Steps

- Launch the `fast` stage one species-stage batch at a time after current queue pressure eases.
- Review pair-set and global-consistency checks before trusting rankings.
- Promote only the top species-specific channels into `MAT-02`.
