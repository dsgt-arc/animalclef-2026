# Proposal: 006-salamander-aliked-body-score-ablation

**Status**: pending rerun
**Created**: 2026-03-10
**Completed**: pending
**Author**: Codex

## Outcome

The prior 2026-03-11 run has been invalidated and its artifacts were removed.

Root cause: the body-masked wildlife-tools path was extracting ALIKED features on the unmasked image and only filtering keypoints after extraction. This experiment has been updated so the body mask is applied to the image before ALIKED extraction, with the square mask kept as a post-extraction safety filter.

The experiment now needs a clean rerun before any raw-vs-body conclusion is trusted.

## Hypothesis

The current body-masked local setup is being under-rewarded because local similarity is scored by raw match counts. Replacing that with `match_ratio` should help body-masked ALIKED more than raw ALIKED.

## Background

Experiment 5 showed:
- `body` beats `raw` on validation clustering
- `spot` remains too sparse
- `ALIKED` is the only local matcher worth keeping in a diagnostic-first run
- the local score path still rewards raw counts rather than normalized match quality

The original version of this experiment tried to isolate that scoring question, but the body-masked implementation was wrong for the intended hypothesis. The corrected rerun keeps the same 2x2 ablation while fixing the local body view so masking happens before feature extraction.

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

1. Keep `local.match_score_mode` with allowed values `matches` and `match_ratio`.
2. Run wildlife-tools body masking in the corrected order: segment body, mask image, then extract ALIKED features.
3. Keep the square body mask as a post-extraction guard so any off-body keypoints introduced by interpolation are still removed.
4. Run four variants: `raw-count`, `raw-ratio`, `body-count`, `body-ratio`.
5. Generate pair benchmarks and clustering summaries for each variant.
6. Compare the four-way matrix against both raw-count and the A0 baseline.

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

- **Confirm if**: `body-ratio` beats `body-count` on ALIKED pair-benchmark ROC-AUC and PR-AUC, and improves or preserves validation clustering under true segment-first ALIKED extraction.
- **Reject if**: `match_ratio` does not improve the body variant over count-based scoring.

## Limitations

- This experiment still does not test body crop or higher local resolution.
- This experiment does not retune calibration or fusion.
