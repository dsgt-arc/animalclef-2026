# Proposal: 007-salamander-squarepad-local-ari-search

**Status**: completed
**Created**: 2026-03-13
**Author**: Codex

## Why

Experiment `003` already showed that `sam3_masked_rgb_square_pad` is the strongest Salamander preprocessing base for absolute validation ARI.

Experiments `005` and `006` explored the local direction first, but only `006` survived as corrected supporting evidence and it still ran on the weaker raw global base.

This experiment combines the winning global setup from `003` with the only local variants still worth testing for absolute Salamander ARI.

## Objective

Find the best non-TTA Salamander configuration for absolute validation `ari_selected` by testing body masking and ALIKED score normalization on top of the `003` square-pad base.

## Fixed Base

- dataset: `SalamanderID2025`
- preprocessing: `sam3_masked_rgb_square_pad`
- global backbone: MegaDescriptor-L-384
- retrieval: `k=50`, `b=50`, `mutual_knn=true`
- clustering: connected components with the same threshold grid as `003`
- calibration: off
- TTA: off

## Variant Matrix

1. `squarepad-control-2ch`
   - exact `003` winner
   - raw local matching
   - `wt_aliked_lg` + `kornia_keynet_adalam`
2. `squarepad-body-2ch`
   - same as control
   - body-masked local channels before extraction
3. `squarepad-raw-aliked-count`
   - ALIKED only
   - raw local matching
   - `match_score_mode=matches`
4. `squarepad-raw-aliked-ratio`
   - ALIKED only
   - raw local matching
   - `match_score_mode=match_ratio`
5. `squarepad-body-aliked-count`
   - ALIKED only
   - body-masked local matching
   - `match_score_mode=matches`
6. `squarepad-body-aliked-ratio`
   - ALIKED only
   - body-masked local matching
   - `match_score_mode=match_ratio`

## Evaluation

Primary metric:
- Salamander validation `ari_selected`

Guardrails:
- validation `pairwise_f1`
- validation `bcubed_f1`
- validation `pred_singleton_rate`
- test `largest_cluster_share_test`
- ALIKED pair-benchmark `roc_auc` and `pr_auc`

## Proof Plan

1. Run a fold-0 discovery sweep across all six variants.
2. Rank variants by Salamander validation `ari_selected`.
3. Confirm only the strongest variants with full cross-validation across all outer folds.
4. Select the winner by mean `ari_selected`, with variance and fragmentation used as tie-breakers.

Operational notes:
- `train.sbatch` is the full six-variant discovery sweep.
- `confirm_cv.sbatch` now defaults to the `SAL-01` confirmation trio:
  - `squarepad-control-2ch`
  - `squarepad-body-aliked-ratio`
  - `squarepad-raw-aliked-ratio`
- `CONFIG_NAMES_CSV` remains available only for ad hoc confirmation overrides.
- Discovery reruns delete each selected variant output before recomputing it, and aggregate discovery reports are emitted only when the current job runs the full six-variant matrix.

## SAL-01 Confirmation Update

The experiment-7 confirmation path is now the dedicated `SAL-01` outer-fold review:

- configs:
  - `squarepad-control-2ch`
  - `squarepad-body-aliked-ratio`
  - `squarepad-raw-aliked-ratio`
- folds: outer folds `0..4`
- total runs: `15`
- launcher default: [confirm_cv.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/confirm_cv.sbatch)
- outputs:
  - `artifacts/cross_val/<variant>/cv_summary.json`
  - `artifacts/cross_val/comparison_squarepad_local_cv_variants.json`
  - `artifacts/cross_val/comparison_squarepad_local_cv_variants.md`

Required capture from the confirmation bundle:

- outer-fold mean/std ARI
- fold winner counts
- threshold variance by fold
- test cluster profile by fold

Promotion gate:

- keep the variant with the best mean `ari_selected` as the default
- prefer the lower-variance / safer-cluster option when mean ARI is close

## Outcome

Completed result:

- discovery fold `0` winner: `squarepad-raw-aliked-ratio` with `ari_selected=0.3051`
- 5-fold confirmation winner: `squarepad-body-aliked-ratio` with mean `ari_selected=0.2459`
- runner-up: `squarepad-raw-aliked-ratio` with mean `ari_selected=0.2321`

Decision:

- treat `squarepad-body-aliked-ratio` as the current best non-TTA Salamander control on the square-pad base
- treat the raw-ratio result as the branch that motivated `008`, not as the stable non-TTA default

## Deliverables

- per-variant outputs under `artifacts/<variant>/`
- pair benchmarks under `artifacts/<variant>/pair_benchmark/`
- aggregate single-fold comparison:
  - `comparison_squarepad_local_variants.json`
  - `comparison_squarepad_local_variants.md`
- aggregate cross-validation comparison:
  - `comparison_squarepad_local_cv_variants.json`
  - `comparison_squarepad_local_cv_variants.md`
