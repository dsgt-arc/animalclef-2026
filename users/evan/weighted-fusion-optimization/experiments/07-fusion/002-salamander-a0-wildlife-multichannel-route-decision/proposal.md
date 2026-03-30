# Proposal: 002-salamander-a0-wildlife-multichannel-route-decision

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: identify the best multichannel wildlife-tools route once `ALIKED`, `DISK`, `SIFT`, and `SUPERPOINT` are fused together

## Background

Single-channel `SAL-20` showed:

- `wt_aliked_lg` `matches + platt` beat every `ALIKED` ratio variant on fold `0`
- but that does not prove the same route still wins once multiple wildlife channels are fused together

This experiment exists to close that gap directly instead of inferring from single-channel results.

## Experimental Design

### Default channel stack

- `wt_aliked_lg`
- `wt_disk_lg`
- `wt_sift_lg`
- `wt_superpoint_lg`

This is the default because:

- all four have already shown useful single-channel or pairbench signal
- `SUPERPOINT` is worth carrying here
- `LoFTR` is left opt-in because route semantics are mixed under `match_ratio` due to the current fallback behavior

### Phase 1: Core-4 grouped-CV route matrix

Run grouped 5-fold CV for:

1. `match_ratio + platt + equal_average`
2. `match_ratio + platt + powell_linear`
3. `matches + platt + equal_average`
4. `matches + platt + powell_linear`

Shared fixed settings:

- raw A0 preprocessing
- `k=300`, `b=300`, `mutual_knn=true`
- same `local_resize_long_edge=384`
- same `local_max_kp=1024`
- same four wildlife-tools channels
- `calibration.method=platt`
- finalist-fusion path, which forces `clustering.method=agglo` so `powell_linear` is a real weighting test

### Phase 2: Optional LoFTR add-on

Only if the core-4 winner is already clear and you still want the true all-five wildlife stack:

- rerun the winning route/fusion combination with `wt_loftr` added to the four-channel set

## Comparison Anchors

- Workspace Salamander A0 baseline:
  - [001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor)
  - `ari_selected=0.1870`
- Single-channel route winner so far:
  - [004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision)
  - `wt_aliked_lg` `matches + platt`
  - fold-0 `ari_selected=0.4624`
- Current best trustworthy broader Salamander stack:
  - [001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point)
  - grouped 5-fold mean `ari_selected=0.3141`

## Promotion Rules

- If the best grouped-CV multichannel result uses `matches + platt`, raw counts become the live multichannel route.
- If the best grouped-CV multichannel result uses `match_ratio + platt`, keep raw counts limited to narrower single-channel wins until more evidence appears.
- If `powell_linear` beats `equal_average` on grouped CV, carry weighted fusion forward.
- If `powell_linear` does not clearly win, keep `equal_average` as the default fusion baseline.

## Required Capture

- grouped 5-fold mean/std `ari_selected`
- Pairwise F1 and BCubed F1
- selected fusion method and route winner
- fold-by-fold variance
- cluster profile and any giant-component failure mode
- artifact health for every grouped-CV root

## Why This Experiment Is Worth Doing Now

- It is the shortest direct answer to the open multichannel question.
- It includes `SUPERPOINT` in the default fused stack.
- It tests route choice and weighting on grouped CV instead of trying to infer them from single-channel fold-0 runs.
