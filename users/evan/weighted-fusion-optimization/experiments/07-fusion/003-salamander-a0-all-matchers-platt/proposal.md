# Proposal: 003-salamander-a0-all-matchers-platt

**Status**: ready-to-run
**Created**: 2026-03-18
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine whether naive full-stack local fusion beats the current wildlife-only core-4 Salamander control

## Hypothesis

Adding the full wildlife-tools and Kornia channel set under `matches + platt` may improve Salamander ARI by recovering complementary local evidence from the strongest Kornia channels, but it may also regress because prior screens showed that `adalam` variants and `wt_loftr` are materially weaker than the current wildlife core.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Previous best-known for target stage: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` raw core-4 `matches + platt + equal_average` grouped 5-fold mean `ari_selected=0.4039`
- Working-knowledge entry to confirm or challenge: `docs/concepts/working-knowledge.md` Salamander current best-known raw core-4 calibrated wildlife fusion entry

## Background

The reviewed local-matching and calibration trail narrows this experiment sharply:

- `experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap` established `k300_b300` as the stronger raw-A0 shortlist branch.
- `experiments/05-local-matching/005-salamander-a0-pairbench-screen` showed the wildlife local stack has real diversity, but pairbench ranking did not map directly to ARI.
- `experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision` closed the wildlife single-channel route on `matches + platt`.
- `experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder` showed the credible Kornia additions are `kornia_disk_smnn + platt` and `kornia_disk_lg + platt`, while `adalam` variants were weak.
- `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` raised the grouped-CV Salamander leader to `0.4039` with a wildlife-only core-4 stack.

That still leaves one untested user-facing question: what happens if the stack is widened all the way to every reviewed wildlife-tools and Kornia channel at once?

## Method

### Approach

Run one grouped 5-fold CV config that keeps the reviewed raw-A0 route fixed and broadens only the local channel set. This isolates the effect of "use them all together" from route, shortlist, and fusion-method changes.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped 5-fold CV, nested tuning enabled |
| Compute | 1 GPU, grouped-CV run, longer wall-clock than the wildlife core-4 control because all 10 local channels are active |
| Dependencies | wildlife-tools local channels, Kornia local channels, MegaDescriptor global backbone |
| Code | `src/animalclef_pipeline/run_experiment.py`, `src/animalclef_pipeline/match/`, `src/animalclef_pipeline/calibrate/`, `src/animalclef_pipeline/fusion/` |

### Procedure

1. Start from the reviewed raw-A0 `k300_b300` branch.
2. Enable all five wildlife-tools channels and all five Kornia channels in one config.
3. Keep `local.match_score_mode=matches`, `calibration.method=platt`, `fusion.method=equal_average`, and `clustering.method=agglo`.
4. Run grouped 5-fold CV and compare directly against the existing wildlife core-4 grouped-CV result.

### Variables

- **Independent**: local channel set (`wildlife core-4` -> `all wildlife + all Kornia`)
- **Dependent**: grouped-CV `ari_selected`, Pairwise F1, BCubed F1, cluster profile, runtime
- **Controlled**: raw A0 preprocessing, global backbone, shortlist branch, score route, calibration method, fusion method, and clustering backend

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | Competition objective and direct promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | Pair-level cluster quality |
| BCubed F1 | Cluster assignment quality |
| Runtime | Cost of using the full channel stack |
| Cluster profile | Giant-component risk, singleton rate, and cluster count shifts |

### Baseline

- Current grouped-CV multichannel control: wildlife core-4 raw `matches + platt + equal_average`, mean `ari_selected=0.4039`
- Best grouped-CV single-channel control: `wt_disk_lg + matches + platt`, mean `ari_selected=0.3831`
- Best finished fold-0 Kornia run: `kornia_disk_smnn + platt`, `ari_selected=0.4173`

### Success Criteria

- **Confirm if**: grouped-CV mean `ari_selected` beats `0.4039` with healthy artifacts
- **Reject if**: grouped-CV mean `ari_selected` is flat or worse than `0.4039`, or the full stack only adds runtime/noise without ARI gain

### Decision Rule

- Promote the all-channel stack only if it beats the reviewed wildlife core-4 control on grouped CV.
- If it underperforms, treat that as negative evidence against naive equal-weight "use everything" fusion.
- If it is close but not better, keep the wildlife core-4 control and reserve later follow-up for narrower weighted-fusion or top-Kornia add-on tests rather than broad all-channel averaging.

## Limitations

- This is intentionally a single direct comparison, not a sweep over weighted fusion or channel pruning.
- Prior evidence already says some included channels are weak, so a negative result may reflect dilution rather than a lack of complementarity in the strongest additions.
