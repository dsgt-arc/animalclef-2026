# Reference: webmaking 2nd Place at AnimalCLEF 2025

**Source**:
- https://ceur-ws.org/Vol-4038/paper_253.pdf
- https://ceur-ws.org/Vol-4038/paper_231.pdf
**Date Captured**: 2026-03-13
**Type**: paper
**Why It Matters Here**: This is the strongest public reference for learned fusion and species-specific refinement on top of a WildFusion-style base.

## Summary

webmaking did not win AnimalCLEF 2025 by simply fine-tuning a classifier head. Their paper describes a five-step cascade: (1) per-species threshold tuning on a MegaDescriptor nearest-neighbor baseline, (2) WildFusion with five local matchers, (3) Lynx-only k-reciprocal reranking, (4) an XGBoost meta-classifier over concatenated MegaDescriptor and MIEW embeddings plus neighbor and metadata features, and finally (5) three species-specific dual-backbone ArcFace models that were inserted as the last refinement stage. The main lesson for this workspace is that the largest gain came from global-plus-local fusion, while ArcFace was a later species-specialized add-on after the base retrieval stack was already strong.

## Key Takeaways

- The biggest jump in their own ablation came from WildFusion, not ArcFace: private score `40.59 -> 61.72`, then XGBoost `-> 64.44`, then Dual-backbone ArcFace `-> 67.42`.
- Their XGBoost stage used architectural diversity directly: concatenated MegaDescriptor-L and MIEW embeddings, ten nearest-neighbor distances, ten neighbor IDs as categorical features, and orientation plus dataset one-hots.
- Their ArcFace stage was species-specific and augmentation-specific, not a generic one-size-fits-all head. Lynx used background-mask removal plus strong crop augmentation; Salamander used metadata orientation handling; Sea Turtle used crop plus hflip.
- Lynx-only k-reciprocal reranking helped only modestly (`+0.37` private) and was expensive enough that they did not extend it to Salamander or Sea Turtle.
- The overview paper reports that webmaking also tried contour masks, alignment, and background blurring, but those preprocessing ideas did not add much on top of the stronger stack.

## Evidence Or Claims Worth Testing

- Learned pairwise fusion over current channels is worth testing, but only after the shortlist and local stack are already credible on ARI.
- `Miew + Mega` is a justified dual-global hypothesis for Lynx because webmaking used exactly that complementarity before any species-specific head.
- Species-specific ArcFace fine-tuning is a later-stage move for this repo, not the first next step. It becomes credible only if the current Miew-centered Lynx path and simple fusion/local options plateau.
- Cheap Lynx-only reranking or mutual-neighbor filtering is plausible, but should be judged against compute cost because the public gain in the paper was small.

## Connections

- Related experiments: [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md#L96), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md#L213)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md#L78)

## Action For This Workspace

- Default to adopt / test / ignore: test selectively.
- Concrete follow-up: for Lynx, finish the current Miew-centered local discovery work first, then test dual-global or learned fusion before committing to species-specific ArcFace code. For Salamander, learned fusion still has higher priority than a new specialist head.

## Confidence And Limits

- Confidence: high
- Main limitation: the stronger Salamander result came from a broader staged stack that may be more complex than needed for this repo's next gain.

## Raw Notes

- Step table in the paper:
  - baseline MegaDescriptor with per-species thresholds: `40.59` private / `37.92` public
  - WildFusion: `61.72` / `58.98`
  - Lynx-only k-reciprocal rerank: `62.09` / `59.09`
  - XGBoost over `Mega + Miew`: `64.44` / `61.89`
  - final species-specific meta-algorithm including Dual-backbone ArcFace: `67.42` / `65.11`
- WildFusion stage used five local matchers: `SuperPoint-LG`, `ALIKE-LG`, `DISK-LG`, `SIFT-LG`, and `LoFTR`.
- ArcFace training details worth remembering:
  - one model per species
  - `90/10` train/val split with `WeightedRandomSampler`
  - staged SGD fine-tuning with partial unfreeze, then full unfreeze, then low-LR finish
  - FAISS retrieval over the fine-tuned embeddings
