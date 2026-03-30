# Proposal: 006-salamander-a0-linear-vs-logistic-followup

**Status**: running
**Created**: 2026-03-18
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: use a fold-`0` scout to decide whether learned `logistic` is worth promoting into a later grouped-CV confirmation against the curated linear Salamander core-4 route

## Hypothesis

If the current Salamander core-4 channels contain useful conditional structure that a weighted sum cannot capture cleanly, `fusion.method=logistic` may beat the best reviewed linear control on grouped 5-fold CV. If the gain from `random_dirichlet` is mostly about better static weights and not about interactions, logistic should be flat or only marginally better.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Current best-known reviewed route: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` grouped 5-fold mean `ari_selected=0.4586`
- Immediate upstream control selector: `experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness`

## Method

### Approach

Freeze the same Salamander wildlife core-4 stack, keep `agglo` fixed, and compare one or two linear controls against a default logistic edge-fusion model on outer fold `0`. The launcher accepts `CONFIG_NAMES_CSV` so the final run can include only the winning linear control from `005` plus `logistic`.

### Variants

| Variant | Purpose | Key overrides |
|---------|---------|---------------|
| `linear-rd-default-control` | carry the default `random_dirichlet` linear route forward if it wins `005` | `fusion.method=linear`, `optimizer=random_dirichlet`, `random_search_samples=128` |
| `linear-rd-1024-sparse-control` | carry the higher-budget sparse linear route forward if it wins `005` | `fusion.method=linear`, `optimizer=random_dirichlet`, `random_search_samples=1024`, `weight_floor=0.0`, `entropy_reg=0.0` |
| `logistic-default` | first learned-fusion challenger | `fusion.method=logistic`, `logistic_c=1.0`, `logistic_class_weight=balanced` |

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, outer fold `0` only from grouped 5-fold CV, nested tuning enabled |
| Fusion stack | wildlife core-4, `match_score_mode=matches`, `calibration.method=platt` |
| Backend | `agglo` only |
| Seed | `42` |
| Code | `src/animalclef_pipeline/fusion/logistic.py`, `src/animalclef_pipeline/stages/fuse_stage.py` |

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level cluster quality |
| BCubed F1 | cluster assignment quality |
| Cluster profile | `n_clusters`, singleton rate, largest-cluster share |
| Model diagnostics | learned coefficients and feature names when available |

### Success Criteria

- Promote logistic to a later grouped-CV confirmation only if it beats the selected linear control on fold `0` with healthy artifacts.
- If logistic is flat or worse on fold `0`, keep the winning linear route from `005` as the anchor and defer `xgboost`.

## Limitations

- Fold `0` is only a scout and cannot replace grouped-CV evidence for working-knowledge updates.
- `logistic` is trained on pair features and can still overfit if the held-out improvement is weak or inconsistent.
- This pack intentionally excludes `xgboost`; that stays later unless logistic shows learned fusion is worth the added variance.
