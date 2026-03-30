# Proposal: 004-salamander-proof-ladder

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` grouped cross-validation reruns only
- Decision target: make the reviewed Salamander improvement story runnable from one species-specialized folder

## Hypothesis

The Salamander review is currently correct but operationally scattered across multiple experiment tracks. If the reviewed configs are pinned into one Salamander-only pack with ordered manifests and a generic launcher, it becomes much easier to rerun the evidence chain from baseline to current best without introducing copy-paste mistakes or track-hopping confusion.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`
- Previous best-known for target species/stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/results.md), `SAL-08` `le448-kp1536` mean `ari_selected=0.3141`
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander species row and Salamander preprocessing/local-matching entries

## Background

The repo-wide Salamander audit on 2026-03-17 established a trustworthy improvement ladder, but the underlying runnable configs live across baseline, preprocessing, global, local, and species-specialized tracks. That is fine for research history and bad for operational clarity when the goal is "show me the Salamander gains from baseline in order."

This pack fixes the organization problem only. It does not claim a new metric result by itself.

## Method

### Approach

Pin Salamander-only grouped-CV configs for the reviewed rungs, define two ordered manifests, and provide a generic dependency-submitting launcher that runs them in sequence.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025` only, `identity_group_kfold`, 5 outer folds |
| Compute | one GPU per rung, submitted as a dependency chain |
| Dependencies | staged `animalclef_pipeline` package, MegaDescriptor, SAM3-backed preprocessing where applicable |
| Code | `src/animalclef_pipeline/__main__.py`, `src/animalclef_pipeline/runners/cross_val.py`, `scripts/slurm/common_job_status.sh` |

### Procedure

1. Pin each reviewed Salamander rung into `configs/`.
2. Define `proof_ladder` and `full_audit` manifest orders.
3. Submit the desired manifest through `submit_chain.sh`.
4. Review each rung's `cv_summary.json` and `_status/` bundle under the pack-local `artifacts/` tree.

### Variables

- **Independent**: the reviewed Salamander config rung being rerun
- **Dependent**: grouped-CV `ari_selected`, then Pairwise F1 and BCubed F1
- **Controlled**: dataset scope, split strategy, runner, output layout, launcher bootstrap, and status contract

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and rerun confirmation metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level clustering quality |
| BCubed F1 | cluster assignment quality |
| Cluster profile | `pred_n_clusters`, singleton rate, and largest-cluster share |
| Artifact health | `cv_summary.json`, `_status/`, and launcher status integrity |

### Success Criteria

- Confirm if: the pack makes the reviewed Salamander ladder runnable from one folder with no ambiguity about order
- Strong success if: each rung can be rerun and reviewed using the same output structure
- Reject if: the pinned configs drift from the reviewed historical settings or the launcher no longer reflects current package entry points

### Decision Rule

- This pack changes workflow only.
- Do not update working knowledge from creating the pack.
- Update working knowledge only after reviewed reruns from this pack reproduce or change the current best-known Salamander claims.

## Limitations

- The pack intentionally duplicates reviewed YAML settings because the config system does not support file includes.
- It is Salamander-only; it is not a mixed-species submission surface.
