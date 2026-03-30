# Reference: Combining Animal Re-ID Models on Small Datasets

**Source**: https://link.springer.com/article/10.1007/s11263-025-02708-9
**Date Captured**: 2026-03-15
**Type**: paper
**Why It Matters Here**: This is a current primary-source argument for local-feature methods and species-specific model combinations when labeled data is limited, which is directly relevant to LynxID2025 and to deciding whether the next step should be TTA or local/fusion search.

## Summary

This IJCV 2026 paper evaluates multiple animal re-identification methods across six species and multiple training-set sizes, then tests a simple model-combination strategy. The most useful transfer is the ranking logic: local-feature methods stay competitive or win when labeled data is limited, the best method varies by species, and carefully chosen combinations can outperform individual models by a large margin. That is a stronger prior for a local-first Lynx search than for spending the next budget on more global-only TTA.

## Key Takeaways

- Method ranking is species-specific; one universal winner should not be assumed.
- Local feature methods remain strong when training data is limited.
- Combining complementary methods can materially outperform any single model.

## Evidence Or Claims Worth Testing

- Lynx should be searched as a species-specific stack rather than as a byproduct of an all-dataset default.
- A single strong local channel on top of MiewID may beat more global-only augmentation work.
- Learned or weighted fusion is worth testing, but only after the best local channels are narrowed down.

## Connections

- Related experiments: [experiments/01-baseline/002-baseline-miew](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt as a search prior.
- Concrete follow-up: prioritize Lynx local-channel discovery and species-specific fusion over additional global-only TTA variants.

## Confidence And Limits

- Confidence: high
- Main limitation: the paper studies retrieval-style re-identification rather than ARI-optimized clustering, so exact gains will not transfer directly.

## Raw Notes

- Published 2026-01-30.
- The paper reports that local feature methods tend to outperform end-to-end methods when training data is limited, while end-to-end methods improve as data grows.
- It also reports that selected model combinations can outperform individual methods by up to about `30%`.
