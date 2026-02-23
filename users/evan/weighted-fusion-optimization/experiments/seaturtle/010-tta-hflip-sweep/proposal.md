# Proposal: 010-tta-hflip-sweep

**Status**: proposed
**Created**: 2026-02-21
**Author**: evan

## Hypothesis

Adding horizontal-flip test-time augmentation for global similarity (`global.tta_hflip=true`) will improve retrieval coverage and reduce over-segmentation.

## Background

Global retrieval is still a bottleneck for sea turtle clustering. TTA is a lightweight way to improve descriptor robustness before local fusion.

## Method

### Sweep Settings

1. `tta-off`
2. `tta-hflip`

Both runs use `miewid-msv3` global model, same local channels, and `powell_linear` fusion.

## Evaluation

Primary: ARI, pairwise recall, singleton count.

Secondary: runtime increase from TTA and pair-coverage changes.
