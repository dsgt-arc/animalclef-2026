# Proposal: 005-salamander-a0-pairbench-screen

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: pair-benchmark quality and runtime, not ARI
- Target scope: `SalamanderID2025` only
- Decision target: rank the single-channel wildlife-tools local matchers before ARI discovery

## Summary

This is the modularized `pairbench` entry point extracted from the shared `SAL-17` raw-A0 ladder.

It keeps:

- the same raw A0 base
- the same winning shortlist branch `k300_b300`
- the same one-channel-per-run exact-runtime discipline

But it writes its own launch manifests and artifacts under this dedicated phase directory so the matcher-screen stage is not mixed with calibration or fusion work.
