# Reference: Alpha Query Expansion for CNN Image Retrieval

**Source**: Filip Radenović, Giorgos Tolias, and Ondřej Chum, “Fine-tuning CNN Image Retrieval with No Human Annotation,” IEEE TPAMI 2019. PDF: https://filipradenovic.github.io/publications/rtc19.pdf
**Date Captured**: 2026-03-23
**Type**: paper
**Why It Matters Here**: This paper is the retrieval-side source for testing α-weighted query expansion as a cheap shortlist-recall augmenter before changing the shared pipeline.

## Summary

Radenović et al. present a CNN image-retrieval system and explicitly add an α-weighted query expansion step as part of the final retrieval recipe. The paper's claim is narrow but useful for this workspace: weighting top retrieved neighbors by similarity before re-querying is more robust than plain average query expansion on their landmark-style benchmarks. That makes αQE a good experiment-local candidate for AnimalCLEF retrieval audits because it can be evaluated without changing training or `src/` logic.

## Key Takeaways

- The paper presents α-weighted query expansion as a retrieval-time post-processing step, not as a model retraining change.
- The method is intended to be more robust than unweighted average query expansion when the initial ranking has a few stronger neighbors and a longer tail of weaker ones.
- The source result is from landmark / particular-object retrieval, so the gain size should not be assumed to transfer directly to animal re-ID.

## Evidence Or Claims Worth Testing

- On strong retrieval branches, αQE may recover true positive pairs that sit just outside the original shortlist budgets.
- The technique is cheap enough to test across current best species-specific retrieval controls before spending more budget on heavier reranking or local matching.
- A confidence gate on top-1 similarity is a sensible workspace extension for lower-precision branches even though that gating rule is not the paper's main contribution.

## Connections

- Related experiments: [008-global-backbone-shortlist-coverage-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit), [009-dual-global-combination-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit), [015-alpha-query-expansion-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit)
- Related working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test
- Concrete follow-up: run αQE as an experiment-local retrieval audit on the current best Salamander, Lynx, and SeaTurtle shortlist controls, then only promote it to downstream ARI validation if the shortlist lift is real.

## Confidence And Limits

- Confidence: medium
- Main limitation: the source task is landmark retrieval rather than animal re-ID, so the expected gain size and failure modes may differ materially.

## Raw Notes

- The TPAMI paper explicitly frames α-weighted query expansion as a more robust alternative to standard average query expansion.
- For this workspace, the strongest fit is stage-specific shortlist auditing rather than direct ARI promotion.
