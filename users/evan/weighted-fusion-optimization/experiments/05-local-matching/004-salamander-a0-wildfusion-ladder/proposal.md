# Proposal: 004-salamander-a0-wildfusion-ladder

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine which matcher and calibration steps actually improve raw A0 before later promotion into the stronger Salamander production stack

## Summary

This experiment pack materializes the queued `SAL-17` and `SAL-18` work:

- a raw-A0 WildFusion-style single-channel ladder
- one-channel pair benchmarking before ARI sweeps
- `none` / `platt` / `isotonic` calibration on fixed local channels
- later finalist fusion with `equal_average` vs `powell_linear`
- the first repo-native `kornia_disk_lg` channel so `kornia + LightGlue` can be compared directly against `kornia + AdaLAM` and `kornia + SMNN`

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline:
  - [001-baseline-megadescriptor/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md)
- Predecessor branch selector:
  - [003-salamander-a0-local-budget-bootstrap/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md)
- Planning note:
  - [2026-03-17-salamander-wildfusion-style-local-plan.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/deep-research/2026-03-17-salamander-wildfusion-style-local-plan.md)

## Method

### Phase A

- resolved by `SAL-16`: use `k300_b300` as the default shortlist branch for this raw-A0 ladder
- retain `k050_b050` only for historical back-checks or explicit runtime-constrained comparisons

### Phase B

- single-channel `pair-bench` screening on wildlife-tools channels:
  - `wt_sift_lg`
  - `wt_disk_lg`
  - `wt_aliked_lg`
  - `wt_loftr`
  - optional completeness arm: `wt_superpoint_lg`

### Phase C

- single-channel fold-0 ARI runs on wildlife-tools channels with:
  - `calibration.method=none`
  - `calibration.method=platt`
  - `calibration.method=isotonic`

### Phase D

- single-channel fold-0 ARI runs on Kornia channels with:
  - `kornia_keynet_adalam`
  - `kornia_keynet_smnn`
  - `kornia_disk_adalam`
  - `kornia_disk_smnn`
  - `kornia_disk_lg`
  - same calibration ladder: `none`, `platt`, `isotonic`

### Phase E

- finalist fusion only after the single-channel winners are known
- compare:
  - `fusion.method=equal_average`
  - `fusion.method=powell_linear`
- force `clustering.method=agglo` for fair weight-learning comparison

## Fixed Defaults

- preprocessing: raw A0
- global model: `megadescriptor-l-384`
- TTA: off
- shortlist branch: `k300_b300` from completed `SAL-16`
- local score mode: `match_ratio`
- wildlife-tools operating point: `local_resize_long_edge=384`, `local_max_kp=1024`
- Kornia operating point: `local_resize_long_edge=384`, `kornia_max_kp=2048`
- calibration sampling:
  - `positive_pairs_per_id=8`
  - `hard_negative_ratio=0.5`
  - `min_pairs_per_channel=100`

## Sources Reviewed

- WildFusion paper
- AnimalCLEF 2025 overview
- DataBoom 1st place
- webmaking 2nd place
- Tim Riggins 7th place
- official wildlife-tools documentation
- official Kornia feature documentation
- installed Kornia `0.8.2` source for `LightGlueMatcher`

## Success Criteria

- a single-channel matcher beats the raw A0 no-local control on `ari_selected`
- calibration helps at least one channel without making the result less trustworthy
- multi-channel fusion is only kept if it beats the best single-channel winner
