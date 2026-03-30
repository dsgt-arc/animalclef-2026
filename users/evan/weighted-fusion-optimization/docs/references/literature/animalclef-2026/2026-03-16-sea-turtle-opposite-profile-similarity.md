# Reference: Sea Turtle Opposite-Profile Similarity

**Source**: Speri et al., "Exploiting facial side similarities for improved sea turtle re-identification" (Ecological Informatics, 2025), https://www.sciencedirect.com/science/article/pii/S1574954125000933
**Date Captured**: 2026-03-16
**Type**: paper
**Why It Matters Here**: This paper gives direct evidence that left and right turtle facial profiles should not be treated as completely separate retrieval universes.

## Summary

The paper studies whether opposite facial profiles can help turtle re-identification and concludes that they can. It recommends search workflows that include both same-side and opposite-side profile matches, and it finds that local-feature methods with flipped queries remain useful even without model retraining. That maps well to this repo because the current multiview mechanism can already combine complementary views before retrieval.

## Key Takeaways

- Left and right facial profiles carry overlapping identity information for turtles.
- Search should not be restricted to only same-side matches when opposite-side evidence exists.
- Query flipping can be useful as a cheap way to expose cross-side similarity.
- Local-feature methods remain competitive when training data is limited.

## Evidence Or Claims Worth Testing

- SeaTurtle should test side-aware multiview retrieval instead of only whole-image pooling.
- A code-light first pass is `none` plus `crop_black` or masked-body view with `tta_hflip=true` on the turtle branch.
- A stronger follow-up is explicit left/right head-profile crops pooled by average.

## Connections

- Related experiments: `experiments/01-baseline/001-baseline-megadescriptor/`
- Related working-knowledge entries: `docs/concepts/working-knowledge.md` SeaTurtleID2022 row

## Action For This Workspace

- Default to adopt / test / ignore: `test`
- Concrete follow-up: if you add turtle head cropping, run `head-left/head-right/full-body` multiview retrieval before spending time on more global-only backbone sweeps.

## Confidence And Limits

- Confidence: `medium`
- Main limitation: the paper is profile-face specific, while the current workspace pipeline operates on generic full-image preprocessing.

## Raw Notes

- The paper argues that opposite facial profiles should be included in the candidate search space.
- It also notes that a local-feature pipeline can benefit from evaluating original and flipped queries when no extra training is available.
