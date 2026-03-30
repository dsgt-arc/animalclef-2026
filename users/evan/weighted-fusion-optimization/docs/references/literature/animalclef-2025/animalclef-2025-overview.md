# Reference: AnimalCLEF 2025 Overview

**Source**:
- https://ceur-ws.org/Vol-4038/paper_231.pdf
**Date Captured**: 2026-03-13
**Type**: paper
**Why It Matters Here**: This is the official competition-level source for the 2025 leaderboard, participant-note count, and the strongest method patterns carried into AnimalCLEF 2026.

## Summary

The overview paper is the best single source for how the 2025 competition actually played out. It reports that AnimalCLEF 2025 had 270 participants across 230 teams, received eight participant-note submissions, and accepted six into the proceedings. It also gives the official placement context for the top systems and highlights that the top two teams looked complementary rather than redundant.

## Key Takeaways

- The public 2025 proceedings include six participant writeups; these are the main prior-year method references worth carrying into this repo.
- DataBoom was the overall winner and was noted as more consistent across species than webmaking.
- The overview reports that webmaking was strongest on Salamanders and Sea Turtles but weak on Lynx, which is directly relevant to species-specialized thinking.
- The overview also highlights a practical Salamander issue: segmentation and cleanup can matter because images may contain artifacts such as human fingers.
- A hypothetical combination of the top two teams would have beaten either team alone, which is a useful reminder that complementary error patterns matter.

## Evidence Or Claims Worth Testing

- Strong global retrieval plus strong local matching is still the main baseline family to beat.
- Salamander-specific preprocessing and cleanup are worth testing because they appeared in winning or near-winning solutions.
- Complementary systems may ensemble better than a single "best" recipe.

## Connections

- Related experiments: [experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation), [experiments/02-preprocessing/007-salamander-squarepad-local-ari-search](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt as competition context, not as a direct implementation spec.
- Concrete follow-up: use this note as the index into the six participant writeups before planning new Salamander strategy work.

## Confidence And Limits

- Confidence: high
- Main limitation: it is a competition overview, not a reproducible implementation guide.

## Raw Notes

- Official top public proceedings notes captured locally:
  - DataBoom 1st
  - webmaking 2nd
  - Tim Riggins 7th
  - already mygo 34th
  - dongyeonkim10 44th
  - DS@GT LifeCLEF 103rd
