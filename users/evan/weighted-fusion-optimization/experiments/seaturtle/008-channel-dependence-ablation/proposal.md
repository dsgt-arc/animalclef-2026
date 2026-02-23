# Proposal: 008-channel-dependence-ablation

**Status**: proposed
**Created**: 2026-02-21
**Author**: evan

## Hypothesis

This ablation measures channel dependence for SeaTurtle under the same fusion setup. Removing specific channels should reveal whether performance is robust or brittle.

## Background

Recent diagnostics show frequent weight concentration on a single matcher. This ablation quantifies each channel family's contribution.

## Method

### Sweep Settings

1. `all-channels`
2. `no-superpoint`
3. `no-aliked`
4. `wildlife-only`
5. `kornia-only`

All runs use `powell_linear`, `k=200`, `b=50`, and `use_ransac_collector=false`.

## Evaluation

Primary: ARI, pairwise recall/F1, singleton count.

Secondary: learned weight distribution and runtime.
