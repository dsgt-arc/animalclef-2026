# Proposal: 002-salamander-a0-kornia-calibration-ladder

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine which Kornia single-channel matcher and calibration method actually improves ARI from the raw-A0 anchor

## Summary

This is the modularized Kornia calibration phase from the shared `SAL-17` ladder.

This pack now follows the raw-count route by default so the Kornia comparison is aligned with the current Salamander wildlife route investigation:

- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- calibrated runs are the default path: `platt,isotonic`
- `none` is still available, but only as an explicit override when you intentionally want an uncalibrated control

It fixes:

- the raw A0 base
- the selected shortlist branch `k300_b300`
- one Kornia local channel per run

and isolates only the calibration comparison for:

- `kornia_keynet_adalam`
- `kornia_keynet_smnn`
- `kornia_disk_adalam`
- `kornia_disk_smnn`
- `kornia_disk_lg`
