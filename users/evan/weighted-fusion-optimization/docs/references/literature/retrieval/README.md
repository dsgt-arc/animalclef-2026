# Retrieval References

These notes support upstream Salamander retrieval work, especially:

- [SAL-05](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/proposal.md)
- [SAL-06](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/proposal.md)

## What Matters Most Here

- Retrieval-side improvements are usually upstream leverage: they determine which same-ID candidates ever reach local matching.
- k-reciprocal reranking is worth testing, but it should be treated as an incremental refinement around a strong control, not a guaranteed breakthrough.
- Multi-view or TTA-style retrieval pooling can help when the base descriptor lacks the right invariances, but the exact views and pooling rule matter.

## Notes

- [Re-ranking Person Re-identification with k-reciprocal Encoding](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/re-ranking-person-re-identification-with-k-reciprocal-encoding.md)
- [Learning Test-Time Augmentation for Content-Based Image Retrieval](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/learning-test-time-augmentation-for-content-based-image-retrieval.md)
- [WildFusion: Individual Animal Identification with Calibrated Similarity Fusion](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/wildfusion-individual-animal-identification-with-calibrated-similarity-fusion.md)
