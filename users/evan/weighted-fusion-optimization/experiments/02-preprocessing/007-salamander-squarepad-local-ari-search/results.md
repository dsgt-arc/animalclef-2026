# Results: 007-salamander-squarepad-local-ari-search

**Status**: `valid`
**Date Completed**: 2026-03-14
**Author**: Codex
**Decision Impact**: adopt `squarepad-body-aliked-ratio` as the current best non-TTA Salamander square-pad local recipe

## Summary

The original discovery sweep (`27992`) found `squarepad-raw-aliked-ratio` as the fold-0 winner at `ari_selected=0.3051`, ahead of `squarepad-body-aliked-ratio` `0.2829` and the 2-channel control `0.2630`.

The later 5-fold confirmation (`28000`) changes the decision. `squarepad-body-aliked-ratio` has the best mean ARI at `0.2459`, ahead of `squarepad-raw-aliked-ratio` `0.2321` and the control `0.2102`, while also showing the best mean Pairwise F1 and BCubed F1. Raw ratio still wins folds `0`, `1`, and `2`, but it collapses badly on fold `4` (`0.1158`), so body ratio ends up with the better mean and much lower variance (`0.0357` vs `0.0829`).

Practical conclusion: the discovery result was a useful scouting signal, but the stable non-TTA default is now `squarepad-body-aliked-ratio`, not raw ratio.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for `SalamanderID2025`; no directly comparable local-matching cross-validation artifact is stored in this workspace.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports Salamander `ari_selected=0.1870`.
- Previous best-known relevant stage: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md` reports fold-0 `sam3_masked_rgb_square_pad` at `ari_selected=0.2752`. That is still the right global-preprocessing anchor, but it is not directly comparable to a 5-fold mean.

## Key Metrics

### Primary Metric

| Variant | Fold-0 ARI | 5-fold Mean ARI | Std ARI | Fold Wins | Delta vs control mean | Notes |
|------|------------|-----------------|---------|-----------|------------------------|-------|
| `squarepad-body-aliked-ratio` | `0.2829` | `0.2459` | `0.0357` | `1 / 5` | `+0.0357` | Best non-TTA mean ARI and most stable variant |
| `squarepad-raw-aliked-ratio` | `0.3051` | `0.2321` | `0.0829` | `3 / 5` | `+0.0219` | Best single-fold result, but unstable |
| `squarepad-control-2ch` | `0.2630` | `0.2102` | `0.0781` | `1 / 5` | `0.0000` | Baseline 2-channel carry-forward |

### Secondary Metrics

| Variant | Mean Pairwise F1 | Mean BCubed F1 | Mean Val Singleton Rate | Mean Seconds/Fold | Notes |
|------|------------------|----------------|-------------------------|-------------------|-------|
| `squarepad-body-aliked-ratio` | `0.2600` | `0.5664` | `0.7147` | `2441.1` | Best mean secondary metrics, but slower |
| `squarepad-raw-aliked-ratio` | `0.2528` | `0.5635` | `0.7235` | `1436.1` | Faster and stronger on fold `0` |
| `squarepad-control-2ch` | `0.2221` | `0.5458` | `0.7755` | `2739.3` | Slowest and weakest mean ARI |

### Fold-by-Fold ARI

| Fold | Control | Raw Ratio | Body Ratio | Winner |
|------|---------|-----------|------------|--------|
| `0` | `0.2630` | `0.3051` | `0.2829` | `raw-ratio` |
| `1` | `0.2027` | `0.2311` | `0.2081` | `raw-ratio` |
| `2` | `0.2506` | `0.3162` | `0.2783` | `raw-ratio` |
| `3` | `0.2576` | `0.1925` | `0.2495` | `control` |
| `4` | `0.0772` | `0.1158` | `0.2107` | `body-ratio` |

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/config.yaml` |
| Selected configs | `configs/squarepad-control-2ch.yaml`, `configs/squarepad-raw-aliked-ratio.yaml`, `configs/squarepad-body-aliked-ratio.yaml` |
| Winning config | `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-body-aliked-ratio.yaml` |
| Discovery output dir | `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/squarepad-raw-aliked-ratio` |
| Confirmation output dir | `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/cross_val/squarepad-body-aliked-ratio` |
| Comparison bundle | `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/cross_val/comparison_squarepad_local_cv_variants.json` and `.md` |
| Job ID(s) | discovery sweep `27992`; outer-fold confirmation `28000` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / folds | `identity_group_kfold`, outer folds `0..4`, nested tuning inner fold `0/3` per outer fold |
| Seed | `42` |

## Artifact Validity Checks

- Log health: `artifacts/run-27992.log`, `slurm-27992.out`, `slurm-27992.err`, `artifacts/cross_val/run-28000.log`, `slurm-cv-28000.out`, and `slurm-cv-28000.err` show no `Traceback`, `ERROR`, or failed-run markers.
- Partial-dataset caveat: yes. These are Salamander-only debug runs. Discovery submissions intentionally backfill missing benchmark rows with `cluster_error_0`.
- Cross-validation integrity: each selected variant has `cv_summary.json` with `n_folds_with_data=5` and explicit `fold_0` through `fold_4` output dirs.
- Reused outputs or stale artifacts: the written conclusion before this update was stale. The current artifact tree reflects the completed 5-fold confirmation job.
- Trust level: high for mean-ARI ranking and high for the repaired aggregate comparison bundle.

## Pipeline QA

- `compare_cv_variants.py` was repaired after the original review so the aggregate cross-validation bundle now resolves fold directories correctly and includes fold winners, thresholds, and test-cluster summaries.
- The discovery sweep and the 5-fold rerun answer different questions. Fold-0 `0.3051` for raw ratio is real, but it does not outweigh body ratio's better 5-fold mean and stability.
- `008` still uses raw ratio as its no-TTA control. That is fine for interpreting the raw-base TTA effect, but it is no longer the correct non-TTA default after `007` confirmation.

## Analysis

- `match_ratio` remains the important lever. Both raw and body ratio variants beat the control on mean ARI.
- The decisive new fact is not fold wins; it is stability. Raw ratio wins `3 / 5` folds, but body ratio avoids the fold-4 collapse and finishes with the best mean ARI.
- For non-TTA Salamander work, the default should now be body-masked ALIKED ratio on the square-pad base.
- The strongest follow-up is to test TTA on the body-ratio base, because `008` only tested TTA on the raw-ratio branch.

## Knowledge Update

- Working-knowledge change required: yes
- If yes: update `docs/concepts/working-knowledge.md` so the `Non-TTA Local Matching on Square-Pad Base` entry records `squarepad-body-aliked-ratio` as the current best non-TTA Salamander recipe, with the earlier raw-ratio fold-0 conclusion treated as superseded by 5-fold evidence. Done in this task.

## Artifacts

- Discovery comparison: `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/comparison_squarepad_local_variants.json`
- 5-fold comparison: `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/cross_val/comparison_squarepad_local_cv_variants.json`
- Winning CV summary: `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/cross_val/squarepad-body-aliked-ratio/cv_summary.json`
- Challenger CV summary: `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/cross_val/squarepad-raw-aliked-ratio/cv_summary.json`
- Status bundle: `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/artifacts/cross_val/_status/final.json`

## Next Steps

- Use `configs/squarepad-body-aliked-ratio.yaml` as the non-TTA Salamander control going forward.
- Run the `008` TTA search on the body-ratio branch if the next question is "does TTA help the actual non-TTA winner?"
- Keep the repaired `comparison_squarepad_local_cv_variants.{json,md}` bundle as the first-stop summary for future `007` reviews; the per-variant `cv_summary.json` files remain the detailed source of truth.
