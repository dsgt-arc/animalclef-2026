# Proposal: 004-salamander-a0-score-mode-calibration-route-decision

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: decide whether the Salamander wildlife-tools route should stay on `match_ratio`, move to a calibrated `match_ratio` branch, or reopen calibrated raw counts as a serious route

## Background

The reviewed evidence currently says:

- `match_ratio + none` works on the raw-A0 wildlife-tools branch
- `raw counts + none` fails badly
- public WildFusion-style systems still justify trying calibration on both score modes

The mistake would be to launch a broad factorial sweep before answering the route question on the best current channel.

This experiment is the narrow route-decision matrix:

- current winner channel: `wt_aliked_lg`
- current best route: `match_ratio`
- open question: does calibration help `match_ratio`, and can calibration rescue raw counts?

## Experimental Design

### Phase 1: ALIKED route matrix

Run exactly four discovery jobs:

1. `wt_aliked_lg` + `match_ratio` + `platt`
2. `wt_aliked_lg` + `match_ratio` + `isotonic`
3. `wt_aliked_lg` + `matches` + `platt`
4. `wt_aliked_lg` + `matches` + `isotonic`

Shared fixed settings:

- raw A0 preprocessing
- `k=300`, `b_local=300`, `mutual_knn=true`
- same `local_resize_long_edge=384`
- same `local_max_kp=1024`
- single wildlife-tools channel only
- `fusion.method=equal_average`
- `clustering.method=components`

### Phase 2: DISK route confirmation

Only if needed, repeat the same 4-run matrix on `wt_disk_lg`.

This is not the default first step because `ALIKED` is the current best-reviewed raw-A0 wildlife-tools channel and should carry the route decision first.

### Phase 3: 5-fold confirmation

Run grouped 5-fold CV only on the single-fold winner from Phase 1 or Phase 2.

## Comparison Anchors

- Workspace Salamander A0 baseline:
  - `experiments/01-baseline/001-baseline-megadescriptor`
  - `ari_selected=0.1870`
- Current raw-A0 wildlife control:
  - `experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder`
  - `wt_aliked_lg` `match_ratio + none`
  - `ari_selected=0.2917`
- Raw-count negative control:
  - `experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder`
  - `wt_aliked_lg` `matches + none`
  - `ari_selected=0.0000`

## Promotion Rules

- Stay on `match_ratio` if the best calibrated ratio variant beats or ties the best calibrated raw variant.
- Reopen the raw-count route only if calibrated raw counts beat the best ratio-calibrated result on `ALIKED`.
- Run `DISK` only if:
  - the best `ALIKED` result is still ambiguous
  - or the raw-count rescue result is competitive enough that route confirmation is warranted
- Promote into grouped CV only if the single-fold winner is clearly ahead and artifact health is clean.

## Required Capture

- `ari_selected`
- Pairwise F1
- BCubed F1
- selected threshold
- predicted cluster count
- singleton count / rate
- max cluster size
- artifact health and any calibration-coverage caveat

## Why This Experiment Is Worth Doing Now

- It is the shortest rigorous path to answer the current route question.
- It converts the recent raw-count failure into a meaningful calibration test instead of leaving the branch half-resolved.
- It keeps compute focused on the best current channel before broadening back out.
