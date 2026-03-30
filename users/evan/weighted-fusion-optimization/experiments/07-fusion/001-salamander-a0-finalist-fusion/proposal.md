# Proposal: 001-salamander-a0-finalist-fusion

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: determine whether multi-channel fusion actually beats the best single-channel winner on the raw-A0 branch

## Summary

This is the modularized finalist fusion phase from the shared `SAL-17` ladder.

It should only be used after the single-channel winners are already known.

The key comparison is:

- `fusion.method=equal_average`
- `fusion.method=powell_linear`

with `clustering.method=agglo` enforced by the shared materializer for fair weight optimization.
