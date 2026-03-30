# Proposal: 006-salamander-a0-wtdisk-isotonic-pchip-check

**Status**: `in-progress`
**Created**: 2026-03-19
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine whether WildFusion-style PCHIP interpolation changes the current Salamander calibrator conclusion on the strongest reviewed wildlife single-channel raw-count route

## Background

Current reviewed workspace evidence says:

- grouped 5-fold Salamander wildlife single-channel winner is `wt_disk_lg` `matches + platt`
- plain `isotonic` lost on the earlier route-decision sweep
- WildFusion and `wildlife-tools` use isotonic regression followed by PCHIP interpolation, which this repo did not previously expose as a separate calibrator

The clean question is not "should calibration be re-searched broadly?" It is:

- on the exact strongest reviewed wildlife single-channel control, does `isotonic_pchip` actually beat plain `isotonic`
- and if so, is that enough to challenge `platt`

## Experimental Design

Run grouped 5-fold CV on exactly one route:

- channel: `wt_disk_lg`
- score route: raw counts
- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- `fusion.method=equal_average`
- `clustering.method=components`

Compare exactly three calibration methods:

1. `platt`
2. `isotonic`
3. `isotonic_pchip`

Shared fixed settings:

- raw A0 preprocessing
- `k=300`, `b=300`, `mutual_knn=true`
- `local_resize_long_edge=384`
- `local_max_kp=1024`
- `count_thresholds=[0.3]`
- same calibration subset caps as the reviewed route-decision experiment:
  - `calib_max_total=420`
  - `calib_max_per_id=6`
  - `val_max_total=600`
  - `val_max_per_id=6`
- same calibration pair sampling:
  - `positive_pairs_per_id=8`
  - `hard_negative_ratio=0.5`
  - `min_pairs_per_channel=100`

## Comparison Anchors

- Current grouped-CV single-channel wildlife control:
  - [004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision)
  - `wt_disk_lg` `matches + platt`
  - mean `ARI 0.3831`
- Previous plain-isotonic wildlife route signal:
  - same `004` experiment
  - `wt_aliked_lg` `matches + isotonic`
  - fold-0 `ARI 0.2660`
- Workspace Salamander baseline:
  - [001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor)
  - fold-0 `ARI 0.1870`

## Promotion Rules

- If `isotonic_pchip <= isotonic`, keep treating plain isotonic losses as the real signal and stop here.
- If `isotonic_pchip > isotonic` but `< platt`, record that PCHIP matters for faithfulness but does not justify changing the Salamander default.
- Only if `isotonic_pchip > platt` on grouped CV should it get a multichannel or species-specialized follow-up.

## Required Capture

- grouped-CV mean/std `ari_selected`
- mean pairwise F1
- mean BCubed F1
- selected threshold distribution across folds
- predicted cluster count across folds
- calibration artifact health
- any per-fold signs that `isotonic_pchip` reduces plateau instability without improving ARI

## Why This Experiment Is Worth Doing Now

- It directly answers the user's question about whether missing PCHIP could explain the current `platt > isotonic` result.
- It keeps the search narrow enough to be interpretable.
- It avoids contaminating the answer with route changes, channel changes, or fusion changes.

## Launch Status

- Launched on 2026-03-19.
- Grouped-CV jobs:
  - `28501` `wtdisk-matches-platt`
  - `28503` `wtdisk-matches-isotonic`
  - `28502` `wtdisk-matches-isotonic-pchip`
