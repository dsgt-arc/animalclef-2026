# Reference: DataBoom 1st Place at AnimalCLEF 2025

**Source**:
- https://ceur-ws.org/Vol-4038/paper_251.pdf
- https://ceur-ws.org/Vol-4038/paper_248.pdf
**Date Captured**: 2026-03-13
**Type**: paper
**Why It Matters Here**: This is the strongest public prior-year method reference for a retrieval-plus-local-matching AnimalCLEF system.

## Summary

DataBoom described a coarse-to-fine pipeline built around global retrieval, shortlist selection, multiple local detector-descriptor matchers, weighted score fusion, and calibrated thresholding for unknown individuals. The overview notes that they improved on WildFusion by adding multiple local matching techniques and using MIEW-ID rather than MegaDescriptor for preselection. The same overview also notes their method was more consistent across species than the runner-up.

## Key Takeaways

- A shortlist-first pipeline with strong local rescoring is the main winning recipe to compare against.
- Multiple local matchers can help, but only if fusion is done carefully.
- Segmentation-aware filtering and Salamander cleanup are practical rather than cosmetic concerns.
- Consistency across species mattered in the final leaderboard, even when another method was better on a specific species.

## Evidence Or Claims Worth Testing

- Salamander segmentation or cleanup may help when local matchers are otherwise distracted by image artifacts.
- Multi-channel local fusion is worth revisiting only after single-channel ranking is clear.
- Better preselection can matter as much as the local stack itself.

## Connections

- Related experiments: [experiments/02-preprocessing/007-salamander-squarepad-local-ari-search](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md#L134)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md#L78)

## Action For This Workspace

- Default to adopt / test / ignore: test the structure, not the exact stack.
- Concrete follow-up: prioritize shortlist quality, local rescoring, and careful fusion before adding more specialized modeling.

## Confidence And Limits

- Confidence: high
- Main limitation: the paper is method-rich but not a drop-in recipe for this repo's current staged pipeline.

## Raw Notes

- Repo-local synthesis also tracks the overview's comment that Salamander images sometimes need segmentation or cleanup to remove artifacts such as fingers.

