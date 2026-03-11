# Proposal: 006-salamander-aliked-body-score-ablation

**Status**: proposed
**Created**: 2026-03-10
**Author**: Codex

## Hypothesis

The current body-masked local setup is being under-rewarded because local similarity is scored by raw match counts. Replacing that with `match_ratio` should help body-masked ALIKED more than raw ALIKED.

## Background

Experiment 5 showed:
- `body` beats `raw` on validation clustering
- `spot` remains too sparse
- `ALIKED` is the only local matcher worth keeping in a diagnostic-first run
- the local score path still rewards raw counts rather than normalized match quality

This experiment isolates that scoring question before changing framing, resolution, calibration, or fusion.

## Method

### Approach

Run a 2x2 ablation on `SalamanderID2025`:
- ROI mode: `raw` vs `body`
- local score mode: `matches` vs `match_ratio`

Use only `wt_aliked_lg` as the local matcher. Keep the global setup identical to experiment 5.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped CV, nested tuning |
| Compute | 1 GPU job, same PACE layout as experiment 5 |
| Dependencies | MegaDescriptor, SAM3, wildlife-tools ALIKED + LightGlue |
| Code | `config.py`, `match/wildlife_backend.py`, `match/kornia_backend.py`, `dataset_predict.py` |

### Procedure

1. Add `local.match_score_mode` with allowed values `matches` and `match_ratio`.
2. Make wildlife-tools and Kornia local channels honor that score mode.
3. Run four variants: `raw-count`, `raw-ratio`, `body-count`, `body-ratio`.
4. Generate pair benchmarks and clustering summaries for each variant.
5. Compare the four-way matrix against both raw-count and the A0 baseline.

### Variables

- **Independent**: local ROI mode, local score mode
- **Dependent**: pair-benchmark ROC-AUC/PR-AUC and validation clustering metrics
- **Controlled**: dataset split, global retrieval, clustering backend, local matcher, local resize, calibration, fusion

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| `roc_auc`, `pr_auc` | ALIKED same-ID vs different-ID pair discrimination |
| `ari_selected` | Selected validation clustering quality |
| `pairwise_f1` | Edge-level clustering quality |
| `bcubed_f1` | Cluster assignment quality |
| `singleton_rate_test` | Test graph fragmentation proxy |

### Baseline

- Primary comparison: `raw-count` within this experiment
- External anchor: `experiments/01-baseline/001-baseline-megadescriptor`

### Success Criteria

- **Confirm if**: `body-ratio` beats `body-count` on ALIKED pair-benchmark ROC-AUC and PR-AUC, and improves or preserves validation clustering.
- **Reject if**: `match_ratio` does not improve the body variant over count-based scoring.

## Limitations

- This experiment does not test body crop or higher local resolution.
- This experiment does not retune calibration or fusion.
