# Reference: Tim Riggins 7th Place at AnimalCLEF 2025

**Source**:
- https://ceur-ws.org/Vol-4038/paper_249.pdf
**Date Captured**: 2026-03-13
**Type**: paper
**Why It Matters Here**: This is a compact public prior for efficient pairwise learned fusion over pretrained global and local features.

## Summary

This paper describes a similarity model based on pretrained embeddings and local keypoint-match counts combined in a gradient-boosted pairwise classifier. The method is notable because it does not require feature-extractor fine-tuning, making it a useful reference for lightweight learned-fusion ideas. In this workspace, it is most relevant as a justification for testing pairwise learned fusion over the existing strong Salamander channels.

## Key Takeaways

- Pairwise boosting over global and local features can be competitive without retraining the backbone.
- Local match counts remain useful as features even when they are not sufficient on their own.
- Learned similarity models are a practical intermediate step before heavy species-specific training.

## Evidence Or Claims Worth Testing

- Logistic, boosted, or other pairwise fusion over the current Salamander channels is justified.
- A lightweight learned-fusion baseline may capture interactions that fixed alpha cannot.

## Connections

- Related experiments: [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md#L96)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md#L78)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: use this as the main public prior for `SAL-04` learned fusion and calibration sweeps.

## Confidence And Limits

- Confidence: medium
- Main limitation: the public note supports the method direction, but not the exact hyperparameters or feature set for this repo.

## Raw Notes

- Useful mental model: "pretrained descriptors + local counts + boosted pair classifier" is already a validated AnimalCLEF pattern.

