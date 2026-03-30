# Proposal: 008-salamander-squarepad-tta-sweep

**Status**: planned
**Created**: 2026-03-13
**Author**: Codex

## Why

Experiment `007` discovery identified the strongest raw-channel no-TTA branch for immediate TTA follow-up, and later 5-fold confirmation established a different non-TTA default.

The raw branch used here is `squarepad-raw-aliked-ratio`, which uses:

- `sam3_masked_rgb_square_pad`
- MegaDescriptor-L-384
- `wt_aliked_lg` only
- `match_score_mode=match_ratio`
- no Kornia channel
- no body/spot local masking

`007` reached validation `ari_selected=0.3051` on fold 0 with this branch, beating the 2-channel square-pad control (`0.2630`) and the previous Salamander best from `003` (`0.2752`).

Later `007` cross-validation changed the non-TTA default to `squarepad-body-aliked-ratio` on mean ARI, but `008` remains the correct raw-branch TTA experiment because it was designed to test whether the fold-0 raw-ratio gain could be amplified with flips.

TTA should be tested as a second-stage experiment so the base stack and the flip policy are not confounded.

Earlier experiments already show that TTA behavior is species-specific:

- `001` suggests Salamander can benefit from stronger embedding TTA in a global-only setting
- `008` extends that question to the stronger `007` local-matching stack and explicitly tests `hflip`, `vflip`, and `hflip+vflip`

## Objective

Take the raw-ratio discovery branch from `007` and test whether global TTA improves Salamander validation `ari_selected` beyond `0.3051`.

## Base Config Strategy

This experiment materializes four TTA configs from a single pinned base YAML.

Pinned default base:
- `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/config.yaml`

That file now mirrors:
- `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-raw-aliked-ratio.yaml`

Optional override:
- set `BASE_CONFIG` to a different reviewed `007` config only if you intentionally want to challenge the default, for example `squarepad-body-aliked-ratio` as a lower-merge fallback
- if `BASE_CONFIG` is unset, the SLURM entrypoints now default to the pinned `008/config.yaml`

## Variants

1. `tta-off`
2. `tta-hflip`
3. `tta-vflip`
4. `tta-hflip-vflip`

## Evaluation

Primary metric:
- Salamander validation `ari_selected`

Guardrails:
- validation `pairwise_f1`
- validation `bcubed_f1`
- validation `pred_singleton_rate`
- test `largest_cluster_share_test`
- runtime cost

Primary comparison target:
- `007` `squarepad-raw-aliked-ratio` with `ari_selected=0.3051`

Promotion rule:
- promote a TTA variant only if it beats the pinned `tta-off` control and also beats the `007` non-TTA baseline on ARI
- if ARI gains are small but largest-cluster share jumps materially, keep the result as diagnostic rather than promoting it

## Proof Plan

1. Materialize the four TTA configs from the chosen base config.
2. Run a fold-0 discovery sweep across all four TTA variants.
3. Compare each TTA variant directly against the pinned `tta-off` control, which is the `007` raw-ratio branch without flips.
4. Confirm only the strongest TTA variants with cross-validation across all outer folds.
5. Choose the winner by mean `ari_selected`, with runtime used as a final tie-breaker.

Operational notes:
- `train.sbatch` is the full four-variant discovery sweep.
- `confirm_cv.sbatch` requires `CONFIG_NAMES_CSV` so confirmation runs cannot silently fall back to all four variants.
- Discovery reruns delete each selected variant output before recomputing it, and aggregate discovery reports are emitted only when the current job runs the full four-variant matrix.

## Deliverables

- generated TTA configs in the run artifacts
- aggregate discovery comparison:
  - `comparison_tta_variants.json`
  - `comparison_tta_variants.md`
- aggregate cross-validation comparison:
  - `comparison_tta_cv_variants.json`
  - `comparison_tta_cv_variants.md`
