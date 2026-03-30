# Reference: already mygo 34th Place at AnimalCLEF 2025

**Source**:
- https://ceur-ws.org/Vol-4038/paper_252.pdf
**Date Captured**: 2026-03-13
**Type**: paper
**Why It Matters Here**: This note is a useful public reference for combining a fine-tuned global backbone with ALIKED and DISK local matchers.

## Summary

already mygo described an open-set Animal Re-ID system based on a fine-tuned Swin-base backbone for high-level features, plus two local pipelines for low-level matching, fused with nearest-neighbor classification and an unknown threshold. The overview describes it as close to the WildFusion template, using DISK and ALIKED and treating the unknown-individual threshold carefully. For this workspace, the most relevant part is not the exact backbone but the fact that ALIKED and DISK remained credible local features in a multilevel fusion design.

## Key Takeaways

- ALIKED and DISK are both reasonable local challengers for Salamander work.
- Threshold choice is a first-class part of open-set performance, not a cleanup detail.
- Adding multiple local channels is plausible, but only if the fusion logic is strong enough to use them well.

## Evidence Or Claims Worth Testing

- Run a single-channel descriptor bakeoff before assuming ALIKED should stay the only local option.
- If multi-channel local fusion is revisited, DISK is a justified challenger.

## Connections

- Related experiments: [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md#L196), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md#L78)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md#L78)

## Action For This Workspace

- Default to adopt / test / ignore: test selectively.
- Concrete follow-up: keep DISK in the local descriptor challenger set, but do not assume a 2-channel fusion helps without evidence.

## Confidence And Limits

- Confidence: medium
- Main limitation: this is a weaker overall placement than the top two teams, so it is more useful for candidate ideas than for default strategy.

## Raw Notes

- This paper is mostly useful as support for "ALIKED plus DISK is still a legitimate combination worth checking carefully."

