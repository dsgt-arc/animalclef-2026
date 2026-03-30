# Proposal: 005-salamander-a0-kornia-tuning-ladder

**Status**: ready-to-run
**Created**: 2026-03-18
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine whether tuned `kornia_disk_lg` can close enough of the ARI gap to justify deeper throughput work, and whether `kornia_disk_smnn` remains the stronger Kornia control after budget tuning

## Hypothesis

The current Kornia results are bottlenecked more by the operating point than by calibration. Reducing keypoint budget, reducing local image scale, and cutting pair volume should improve runtime substantially, and one of those tuned settings may preserve enough ARI to stay alive as a narrow Kornia finalist.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Previous best-known Kornia fold-0 controls:
  - `kornia_disk_smnn + platt`: `ARI 0.4173`
  - `kornia_disk_lg + platt`: `ARI 0.3734`
- Previous best-known Salamander grouped-CV route:
  - `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision`
  - grouped 5-fold mean `ari_selected=0.4586`

## Method

### Approach

Use one materialized Salamander-only pack with three discovery phases:

1. `disk_lg_budget`
2. `disk_lg_pair_volume`
3. `disk_smnn_budget`

Then promote only selected winners into grouped 5-fold CV using the same generated configs under `RUNNER_KIND=cross_val`.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped outer fold `0/5`, nested tuning enabled |
| Base route | raw A0 `k300_b300`, `local.match_score_mode=matches`, `fusion.uncalibrated_local_normalization=none` |
| Calibration | `platt` only |
| Local scope | Kornia-only, one channel per run |
| Code | `src/animalclef_pipeline/config.py`, `src/animalclef_pipeline/match/lightglue.py`, `src/animalclef_pipeline/match/kornia_backend.py`, this experiment pack |

### Decision Rules

- Discovery: choose by fold-0 `ari_selected`
- Tie-breaker: prefer the faster config if ARI is within `0.01`
- Promotion: only grouped 5-fold results may change shared defaults or working knowledge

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
| Runtime | key tradeoff for Kornia viability |
| Cluster profile | `n_clusters`, singleton rate, largest-cluster share |

## Limitations

- `disk_lg_pair_volume` must usually be launched with the winning anchor from `disk_lg_budget`.
- This pack does not attempt the heavier Kornia throughput refactor; it is the gate for deciding whether that work is worth doing.
