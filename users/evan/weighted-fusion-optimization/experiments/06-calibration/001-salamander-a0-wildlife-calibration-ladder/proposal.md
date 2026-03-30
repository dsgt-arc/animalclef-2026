# Proposal: 001-salamander-a0-wildlife-calibration-ladder

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine which wildlife-tools single-channel matcher and calibration method actually improves ARI from the raw-A0 anchor

## Summary

This is the modularized wildlife-tools calibration phase from the shared `SAL-17` ladder.

It fixes:

- the raw A0 base
- the selected shortlist branch `k300_b300`
- one wildlife-tools local channel per run

and isolates only the calibration question:

- `none`
- `platt`
- `isotonic`
