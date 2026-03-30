# Results: 001-salamander-aliked-b050-backend-sweep

**Status**: `pending`
**Date Completed**: not completed; canceled on 2026-03-19
**Author**: Codex
**Decision Impact**: canceled on user request before review; no backend conclusion should be drawn from this pack

## Summary

Canceled on user request on `2026-03-19`.

- child jobs `28506`, `28507`, and `28508` were canceled
- generated `artifacts/` and launcher logs were removed
- keep the proposal, configs, and launcher script only as a dormant pack that can be relaunched later if needed

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`
- Relevant single-channel local reference: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/results.md), grouped mean `ari_selected=0.3141`
- Current overall reviewed Salamander leader: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md), grouped mean `ari_selected=0.4586`

## Key Metrics

### Primary Metric

| Variant | Mean ARI Selected | Delta vs main compare target | Notes |
|------|--------------------|------------------------------|-------|
| pending | pending | pending | pending |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | Clusters | Singleton Rate | Notes |
|------|-------------|-----------|----------|----------------|-------|
| pending | pending | pending | pending | pending | pending |

## Reproducibility

| Field | Value |
|------|-------|
| Configs | `configs/components-k300-b050-aliked-platt.yaml`, `configs/agglo-k300-b050-aliked-platt.yaml`, `configs/hdbscan-k300-b050-aliked-platt.yaml` |
| Output root | `experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/artifacts/cross_val` |
| Registry path | `experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/artifacts/cross_val/<run>/experiment_registry.jsonl` |
| Job IDs | canceled: `28506`, `28507`, `28508` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, 5-fold CV, nested tuning enabled |
| Seed | `42` |
| Runtime | not reviewed; run canceled before completion |

## Artifact Validity Checks

- Log health: not applicable; run canceled before review
- Partial-dataset caveat: yes, Salamander-only comparison pack
- Submission / summary integrity: not applicable; artifacts were cleaned on cancellation
- Reused outputs or stale artifacts: none retained after cleanup
- Status contract integrity: not applicable after cleanup
- Trust level: no result retained

## Pipeline QA

- Config/registry consistency: config set is preserved and still launchable
- Evaluation protocol issues: none reviewed; run canceled before analysis
- Implementation concerns: none from this canceled run
- Error summary: none; cancellation was intentional

## Analysis

No experiment conclusion. This pack was canceled before review, and its generated outputs were intentionally removed.

## Knowledge Update

- Working-knowledge change required: no
- If yes: update the Salamander backend guidance for the fixed `k=300, b=50, wt_aliked_lg, platt` route only
- If no: the run was canceled and produced no reviewed evidence

## Artifacts

| Type | Location |
|------|----------|
| Proposal | `experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/proposal.md` |
| Configs | `experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/configs/` |
| Launcher | `experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/submit_backend_sweep.sbatch` |
| Output root | cleaned on cancellation |
| Registry | cleaned on cancellation |

## Next Steps

- None unless the user explicitly asks to relaunch this pack.
