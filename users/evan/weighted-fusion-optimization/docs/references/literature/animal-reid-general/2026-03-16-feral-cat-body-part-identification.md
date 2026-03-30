# Reference: Body-Part-Based Identification in Feral Cats

**Source**: Akbar et al., "Body-part-based individual feral cat identification from camera trap images using deep learning" (Ecological Informatics, 2025), https://www.sciencedirect.com/science/article/pii/S1574954125002675
**Date Captured**: 2026-03-16
**Type**: paper
**Why It Matters Here**: Feral cats are the closest accessible felid evidence for deciding which Lynx views are likely to matter.

## Summary

This paper evaluates multiple body regions for individual feral cat identification and reports that left-body spots were the strongest single cue, with right-body spots close behind. It also reports that combining some parts can improve accuracy, but not every combination helps. That is exactly the pattern seen in your Salamander multiview result: the right extra view can help a lot, but naive view addition is not automatically good.

## Key Takeaways

- Side/body pattern regions can dominate identity signal for felids.
- Left and right body views are both useful, but not interchangeable.
- Some part combinations improve accuracy; others add noise.
- This supports small, curated multiview sets over large indiscriminate view banks.

## Evidence Or Claims Worth Testing

- Lynx should prioritize flank-aware multiviews over generic whole-image multiviews.
- A 2-view or 3-view Lynx stack is more plausible than a large multi-crop bank.
- If local channels are added, use them on the same side-aware branch rather than after global-only pooling.

## Connections

- Related experiments: `experiments/02-preprocessing/002-lynx-crop-black-ablation/`, `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/`
- Related working-knowledge entries: `docs/concepts/working-knowledge.md` LynxID2025 entries

## Action For This Workspace

- Default to adopt / test / ignore: `test`
- Concrete follow-up: once `LYNX-01` finishes, run a side-aware Lynx global sweep instead of spending more time on plain `crop_black` ablations.

## Confidence And Limits

- Confidence: `medium`
- Main limitation: feral-cat body regions are only an analogue for Lynx, not a direct benchmark on the challenge data.

## Raw Notes

- The article abstract reports that flank/body regions are the strongest single-part cues and that combinations of parts can improve performance.
- That is a good conceptual match for "small curated multiviews" in this repo.
