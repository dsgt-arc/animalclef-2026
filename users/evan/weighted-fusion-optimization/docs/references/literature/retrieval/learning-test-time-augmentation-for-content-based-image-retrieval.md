# Reference: Learning Test-Time Augmentation for Content-Based Image Retrieval

**Source**: Tursun, O., Denman, S., Sridharan, S., Fookes, C. "Learning test-time augmentation for content-based image retrieval." Computer Vision and Image Understanding 222 (2022): 103494. https://doi.org/10.1016/j.cviu.2022.103494
**Date Captured**: 2026-03-15
**Type**: paper
**Why It Matters Here**: This is a direct retrieval paper showing that learned or hand-picked test-time augmentation can improve global retrieval when descriptor invariance is the bottleneck.

## Summary

This paper studies automatic test-time augmentation for content-based image retrieval and shows that pooling features from multiple augmented views can improve retrieval quality without retraining the base network. The practical point for this repo is not to copy the reinforcement-learning search procedure, but to treat small multi-view pools as legitimate retrieval-side experiments rather than as classification-style augmentation noise. It supports running a compact Salamander multiview sweep around the current best view instead of assuming the best single preprocessing mode is automatically the best retrieval ensemble.

## Key Takeaways

- Retrieval can improve when multiple augmented views are pooled at inference time.
- The benefit depends on the selected views and how their features are combined.
- TTA-style retrieval changes are upstream: they affect which same-ID neighbors are even available to local matching.

## Evidence Or Claims Worth Testing

- Keep the multiview search small and structured around the best known single Salamander view.
- Compare `average` and `max` pooling because different view pairs may need different dominance behavior.
- Evaluate multiview on shortlist recall and ARI together, not recall alone.

## Connections

- Related experiments: [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/proposal.md)
- Related working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test selectively.
- Concrete follow-up: run `SAL-05` with restrained two-view and one three-view Salamander pools, then promote only if the ARI gain survives CV review.

## Confidence And Limits

- Confidence: medium
- Main limitation: the paper optimizes augmentation policies on other retrieval domains, not SalamanderID clustering.

## Raw Notes

- The paper strengthens the case for a small multiview retrieval sweep, but it does not justify a large search over many views or heavy learned policy work in this repo.
