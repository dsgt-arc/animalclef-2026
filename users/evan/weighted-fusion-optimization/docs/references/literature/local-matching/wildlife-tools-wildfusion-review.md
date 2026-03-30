# Reference: wildlife-tools WildFusion Review

**Source**:
- https://wildlifedatasets.github.io/wildlife-tools/examples/similarity/
- https://wildlifedatasets.github.io/wildlife-tools/examples/similarity/#wildfusion
- https://github.com/WildlifeDatasets/wildlife-tools
**Date Captured**: 2026-03-17
**Type**: documentation
**Why It Matters Here**: The Salamander WildFusion-style ladder is built on wildlife-tools channels, so the official examples are the closest implementation prior for how these matcher families are intended to be used.

## Summary

wildlife-tools presents similarity estimation as a composed pipeline over global and local channels, with WildFusion-style examples that use local match counts and calibration as first-class pieces of the workflow. The docs are much closer in spirit to raw local evidence plus calibration than to the repo's current Salamander-specific `match_ratio` plus uncalibrated rank normalization path. That does not invalidate the repo's historical ratio-based wins, but it does justify a separate paper-faithful comparison branch.

## Key Takeaways

- wildlife-tools treats calibrated similarity fusion as a core workflow, not an optional cleanup step.
- The WildFusion examples are naturally aligned with raw local evidence collection before calibration.
- The official docs support evaluating the LightGlue-backed wildlife-tools families as separate local channels before later fusion.

## Evidence Or Claims Worth Testing

- A raw-count Salamander branch with `none`, `platt`, and `isotonic` calibration is justified by the official wildlife-tools workflow.
- The existing ratio-based branch should be treated as a repo-specific optimization, not as the only faithful way to use wildlife-tools.

## Connections

- Related experiments: [experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder), [experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: compare the current ratio branch against the paper-faithful raw-count branch on the same `k300_b300` Salamander A0 base before deciding which score path deserves later fusion work.

## Confidence And Limits

- Confidence: medium
- Main limitation: the docs show intended usage patterns, not AnimalCLEF 2026 ARI results.
