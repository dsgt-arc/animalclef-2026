# Reference: dongyeonkim10 44th Place at AnimalCLEF 2025

**Source**:
- https://ceur-ws.org/Vol-4038/paper_245.pdf
- https://github.com/dongyeon1031/AnimalCLEF2025
**Date Captured**: 2026-03-13
**Type**: paper
**Why It Matters Here**: This is the most directly relevant public note for Salamander-specific preprocessing, orientation normalization, and TTA ideas.

## Summary

This paper describes a three-matcher fusion using MegaDescriptor, ALIKED, and EVA02 with WildFusion-style calibration, species-specific preprocessing, Salamander orientation normalization, and 5-crop test-time augmentation. It is not a top-leaderboard method overall, but it contains several Salamander-specific ideas that align closely with the current direction of this workspace. The most relevant parts are preprocessing specialization, metadata-driven orientation handling, and TTA rather than the exact model stack.

## Key Takeaways

- Salamander orientation normalization is a credible public idea, not just an internal hypothesis.
- The public description indicates the Salamander canonicalization was metadata-driven and mapped all images into a shared `top` frame.
- Species-specific preprocessing can be an important lever even when the overall system is not top-ranked.
- TTA is a real prior for Salamander work and should not be treated as speculative.

## Evidence Or Claims Worth Testing

- TTA on the current Salamander winner is worth running.
- Metadata-driven Salamander canonicalization should be tested before heavier species-specific model training.
- Extra semantic/global channels can be considered only after the current base is confirmed.

## Connections

- Related experiments: [experiments/02-preprocessing/008-salamander-squarepad-tta-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md#L61)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md#L68)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: use this as supporting prior for `SAL-02` TTA and for `SAL-13` Salamander orientation canonicalization.

## Confidence And Limits

- Confidence: medium
- Main limitation: the note supports the direction, but not necessarily the exact stack or ranking for this repo.

## Raw Notes

- Search snippets and the linked public repository indicate the Salamander rotation rule was metadata-driven:
- `right` images rotated `90` degrees counter-clockwise
- `bottom` images rotated `180` degrees
- `left` images rotated `90` degrees clockwise
- This effectively canonicalized Salamanders into the `top` frame before TTA.
