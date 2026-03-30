# Proposal: 003-salamander-a0-local-budget-bootstrap

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025`
- Decision target: choose the first raw-A0 local-matching shortlist budget branch to carry into later Salamander local sweeps

## Hypothesis

Raw A0 Salamander is heavily fragmented because it relies on global similarity only. Adding a single `wt_aliked_lg` local channel should recover some same-ID links even without square-pad preprocessing. The open question is whether the original shortlist density `k=50`, `b=50` is enough for that local channel to matter, or whether a much denser `k=300`, `b=300` shortlist is worth the extra runtime and merge risk.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which does not use this repo's local-matching stack for Salamander
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`
- Previous best-known later-stage Salamander local stack: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/results.md), but that result already includes square-pad preprocessing and should not be conflated with this raw-A0 bootstrap
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander row and Salamander local/preprocessing notes

## Background

The repo already proved that local matching matters on stronger Salamander stacks, but the first question you asked here is earlier in the ladder: what happens if local verification is introduced directly on raw A0?

This experiment intentionally does not mix in square-pad preprocessing, TTA, spot masking, multiview retrieval, or operating-point sweeps. It is a raw-A0 bootstrap to choose the shortlist budget branch that later local work should build on.

## Method

### Approach

Run two Salamander-only fold-0 discovery jobs, one at the original shortlist budget and one at a dense shortlist budget, while holding the local channel fixed to `wt_aliked_lg`.

### Setup

| Component | Details |
|-----------|---------|
| Base anchor | [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/config.yaml) |
| Dataset | `SalamanderID2025` only |
| Preprocessing | raw A0 (`default_mode: none`) |
| Global branch | `megadescriptor-l-384`, no TTA |
| Local branch | single `wt_aliked_lg` channel, `match_ratio`, no spot masking |
| Variant 1 | `k=50`, `b=50` |
| Variant 2 | `k=300`, `b=300` |
| Launchers | [train-k050-b050.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/train-k050-b050.sbatch), [train-k300-b300.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/train-k300-b300.sbatch) |

### Procedure

1. Run the `k=50`, `b=50` local bootstrap first.
2. Compare it directly against the Salamander A0 baseline.
3. Run the `k=300`, `b=300` bootstrap second.
4. Choose one shortlist budget branch before launching any later Salamander local follow-ups.

### Variables

- **Independent**:
  - retrieval `k`
  - retrieval `b`
- **Dependent**:
  - `ari_selected`
  - `pairwise_f1`
  - `bcubed_f1`
  - test cluster profile
  - runtime
- **Controlled**:
  - raw preprocessing
  - global model
  - TTA
  - local channel family
  - local score mode
  - fusion method
  - clustering backend

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and branch-selection metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level clustering quality |
| BCubed F1 | cluster assignment quality |
| Largest-cluster share | merge-risk check |
| Singleton rate | fragmentation check |
| Runtime | cost of the denser shortlist branch |

### Success Criteria

- Step-1 success: `k=50`, `b=50` with `wt_aliked_lg` beats the raw A0 Salamander baseline
- Step-2 success: `k=300`, `b=300` beats the `50/50` local bootstrap strongly enough to justify using the denser shortlist for later local experiments
- Reject the dense branch if it mainly adds runtime or merge risk without a clear ARI gain

### Decision Rule

- Promote by ARI first.
- Use the chosen shortlist budget as the base for later Salamander local experiments.
- Do not start broader local sweeps until one of these two branches is selected.

## Limitations

- This is discovery only, not grouped-CV confirmation.
- The comparison is intentionally raw-A0 only; it should not be interpreted as a replacement for the later square-pad Salamander stack.
