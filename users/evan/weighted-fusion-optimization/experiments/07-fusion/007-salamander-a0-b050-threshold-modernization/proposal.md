# Proposal: 007-salamander-a0-b050-threshold-modernization

**Status**: ready-to-run
**Created**: 2026-03-18
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: answer the Salamander `B=50` threshold-route questions, including a first soft-confidence summary challenger, before writing larger matcher-score code

## Hypothesis

At `retrieval.b=50`, the current single-threshold `[0.3]` route is probably leaving signal on the table. A multi-threshold local channel family, calibrated and then fused, should beat the historical single-threshold control. Adding simple confidence summaries such as `sum_confidence` and `mean_confidence` may outperform count-only ladders without needing a larger matcher redesign. The best `B=50` route may also depend on local evidence supply, so the right local operating point at `B=50` may differ from the higher-budget `k300_b300` branch. If the route improves, weighted or learned fusion should capture it better than plain equal averaging once the wildlife core-4 stack is restored.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`
- Previous best-known for target branch:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md), grouped 5-fold core-4 leader `ari_selected=0.4586` on `k300_b300`
  - branch-local B50 reference: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md), `k050_b050` single-channel `wt_aliked_lg` fold-0 `ari_selected=0.2266`
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander raw A0 local / calibration / fusion entries

## Background

The new threshold research says the immediate low-risk move is not another tiny one-threshold sweep. It is to stop treating `local.count_thresholds` as one scalar and instead evaluate a calibrated threshold family. That question is especially worth testing at `B=50`, where shortlist pressure is tighter and weak local evidence should fail faster.

This pack therefore stages the question in four layers:

1. isolate the threshold and calibration route in a single-channel ALIKED setting
2. check whether the route still wants the same local evidence budget
3. promote the winning route into the wildlife core-4 fusion stack
4. test whether weighted or learned fusion actually exploits the richer threshold family

## Method

### Approach

Use one materialized grouped-CV pack with four phases:

1. `route_surface`
2. `budget_surface`
3. `core4_fusion`
4. `learned_fusion`

Each later phase is intentionally designed to inherit the earlier winner instead of launching a broad factorial sweep up front.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped 5-fold CV, nested tuning enabled |
| Global branch | raw A0 `MegaDescriptor-L-384` |
| Shortlist | `k=50`, `b=50`, `mutual_knn=true` |
| Initial local branch | `wt_aliked_lg` only |
| Later local branch | wildlife core-4 `wt_aliked_lg`, `wt_disk_lg`, `wt_sift_lg`, `wt_superpoint_lg` |
| Compute | 1 GPU per grouped-CV job, modest fan-out only |
| Code | `src/animalclef_pipeline/match/`, `src/animalclef_pipeline/stages/local_match_stage.py`, `src/animalclef_pipeline/stages/fuse_stage.py`, this experiment pack's materializer |

### Procedure

1. Run `route_surface` first and review the winner.
2. Carry that winner into `budget_surface`.
3. Carry the winning route and budget into `core4_fusion`.
4. Promote only the strongest weighted linear control into `learned_fusion`.
5. Keep later code ideas such as histograms, AUC-style summaries, and beta calibration out of this pack unless the current route shows real signal.

### Variables

- **Independent**: threshold family, confidence-summary inclusion, score mode, calibration method, local evidence budget, fusion method
- **Dependent**: grouped-CV `ari_selected`, Pairwise F1, BCubed F1, cluster profile, calibration health, runtime
- **Controlled**: dataset, global branch, shortlist budget `B=50`, split protocol, seed

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and direct promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level cluster quality |
| BCubed F1 | cluster assignment quality |
| Cluster profile | `n_clusters`, singleton rate, and largest-cluster share |
| Calibration health | channel coverage, skipped channels, and whether the fitted route is stable enough to trust |
| Runtime | cost of richer threshold families and later fusion methods |

### Baseline

- Raw A0 global-only Salamander baseline: `0.1870`
- Branch-local B50 ALIKED control: fold-0 `0.2266`
- Current best-reviewed overall Salamander core-4 route on higher shortlist budget: grouped-CV mean `0.4586`

### Success Criteria

- **Confirm if**: multi-threshold calibrated routing beats the single-threshold control at `B=50`
- **Strong promotion if**: the B50 route also survives core-4 weighted or learned fusion with clean grouped-CV artifacts
- **Reject if**: the richer route is flat, unstable, or only adds runtime without ARI gain

### Decision Rule

- Promote multi-threshold routing only if it beats the single-threshold control on grouped CV.
- Promote a new local evidence budget only if it improves grouped-CV ARI or clearly improves cluster safety while effectively tying ARI.
- Promote learned fusion only if it beats the best weighted or equal-average B50 control with healthy artifacts.
- Do not claim this replaces the reviewed `k300_b300` Salamander default unless the B50 route is competitive enough to matter as a true branch challenger.

## Limitations

- This pack answers the threshold-modernization questions that are currently runnable in `src/`.
- It now covers a narrow first cut of soft-confidence summaries (`sum_confidence`, `mean_confidence`) but not histograms, threshold-AUC summaries, or beta calibration.
- Wildlife-tools `MatchLightGlue` fixes LightGlue width and depth adaptivity internally, so this pack can change keypoint supply and threshold families but not all wildlife-tools matcher internals.
