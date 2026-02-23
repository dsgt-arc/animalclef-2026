# Proposal: 009-global-ensemble-sweep

**Status**: proposed
**Created**: 2026-02-21
**Author**: evan

## Hypothesis

A multi-model global stage (`miewid-msv3` + `megadescriptor-l-384`) can improve candidate retrieval quality and reduce downstream over-segmentation vs a single global model.

## Background

Before adding complex TTA, this sweep tests a simpler global diversity knob that is already supported in the pipeline.

## Method

### Sweep Settings

1. `miew-only`
2. `mega-only`
3. `miew-mega`

All runs keep local channels, calibration, and fusion settings fixed.

## Evaluation

Primary: ARI, pairwise recall, singleton count.

Secondary: runtime and pair-coverage diagnostics.
