# Proposal: 005-salamander-a0-random-dirichlet-robustness

**Status**: ready-to-run
**Created**: 2026-03-18
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine whether the early `random_dirichlet` advantage over `powell` is real on grouped 5-fold CV, and whether a higher-budget random search raises the ceiling further

## Hypothesis

The current partial `004` evidence suggests `agglo + linear/random_dirichlet` is stronger than `agglo + linear/powell`, but the signal is still based on incomplete folds and a rough objective. A focused all-5-fold rerun on the strongest backend should separate a real optimizer advantage from fold noise. If the gain is driven by broader search coverage rather than luck, a higher-budget `random_dirichlet` variant with looser sparsity constraints should do at least as well as the default settings.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Previous best-known reviewed route: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` grouped 5-fold mean `ari_selected=0.4586`
- Interrupted broad follow-up: `experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix`

## Method

### Approach

Freeze the current Salamander wildlife core-4 stack, keep `agglo` fixed, and run only three grouped-CV variants:

1. `powell` control
2. `random_dirichlet` default settings
3. `random_dirichlet` high-budget sparse-search challenger

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped 5-fold CV, nested tuning enabled |
| Fusion stack | wildlife core-4, `match_score_mode=matches`, `calibration.method=platt` |
| Backend | `agglo` only |
| Seed | `42` for all variants |
| Code | `src/animalclef_pipeline/fusion/weighted_sum.py`, `src/animalclef_pipeline/stages/fuse_stage.py` |

### Variants

| Variant | Purpose | Key overrides |
|---------|---------|---------------|
| `agglo-powell-control` | current weighted control | `fusion.optimizer=powell` |
| `agglo-random-dirichlet-default` | check whether the default global random search beats the local search over all folds | `fusion.optimizer=random_dirichlet`, `random_search_samples=128` |
| `agglo-random-dirichlet-1024-sparse` | test whether the maximum improves with broader search and weaker anti-sparsity bias | `random_search_samples=1024`, `weight_floor=0.0`, `entropy_reg=0.0` |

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
| Selected thresholds | whether improved weights only work through unstable threshold changes |

### Success Criteria

- Confirm `random_dirichlet` if its grouped 5-fold mean `ari_selected` beats the `powell` control with healthy artifacts.
- Treat the high-budget variant as useful only if it beats both the default `random_dirichlet` settings and the current reviewed `0.4586` best-known mean.
- Do not promote any setting from partial folds alone.

## Limitations

- This still uses one seed, so it addresses fold noise first, not seed variance.
- The high-budget variant can show a higher ceiling but may also simply overfit the current split seed.
- This experiment does not answer the later `linear` vs `logistic` vs `xgboost` question; it only decides whether `linear/random_dirichlet` deserves to replace `linear/powell` as the curated anchor.
