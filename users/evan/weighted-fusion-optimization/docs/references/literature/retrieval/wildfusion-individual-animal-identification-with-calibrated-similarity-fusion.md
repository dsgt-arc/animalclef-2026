# Reference: WildFusion: Individual Animal Identification with Calibrated Similarity Fusion

**Source**: Cermak, V., Picek, L., Adam, L., Neumann, L., Matas, J. "WildFusion: Individual Animal Identification with Calibrated Similarity Fusion." arXiv:2408.12934. https://arxiv.org/abs/2408.12934
**Date Captured**: 2026-03-15
**Type**: paper
**Why It Matters Here**: WildFusion is the closest public pipeline prior to this repository’s global-plus-local fusion design.

## Summary

WildFusion combines global and local similarity signals with score calibration and reports a large gain from the fused pipeline over either source alone. The paper is not specifically about clustering, but it is a strong prior that animal re-identification quality depends on getting the upstream similarity matrix right before worrying too much about downstream graph conversion. For this workspace, it supports treating Salamander retrieval and local matching as the highest-leverage parts of the stack.

## Key Takeaways

- Global and local similarities are complementary when they are calibrated and fused carefully.
- Upstream similarity quality is the main asset; downstream graph or clustering choices only work with the matrix they receive.
- Species-agnostic public priors are strong enough to justify upstream retrieval work before backend clustering sweeps.

## Evidence Or Claims Worth Testing

- Improve the global retrieval side when shortlist recall looks like the bottleneck.
- Keep retrieval and local experiments ahead of backend clustering work.
- Revisit fusion or calibration only after the strongest upstream Salamander stack is known.

## Connections

- Related experiments: [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/proposal.md), [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/proposal.md)
- Related working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt as design prior, test concrete implications locally.
- Concrete follow-up: keep Salamander work focused on retrieval, local matching, and later fusion calibration before investing more time in clustering backend changes.

## Confidence And Limits

- Confidence: high
- Main limitation: the paper evaluates identification accuracy, not AnimalCLEF 2026 clustering ARI directly.

## Raw Notes

- WildFusion is the broad prior behind treating `SAL-05` and `SAL-06` as higher impact than a clustering sweep while `SAL-08` is still in flight.
