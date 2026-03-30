# Reference: Lynx Identification Uses Both Flanks

**Source**: KORA, "Monitoring lynx with camera traps", https://www.kora.ch/en/species-and-genetics/monitoring-lynx-with-camera-traps
**Date Captured**: 2026-03-16
**Type**: article
**Why It Matters Here**: This is a direct operational source showing that lynx identification is flank-pattern driven and that both sides matter.

## Summary

KORA's monitoring workflow states that lynx are identified by coat pattern and that both flanks are photographed because the fur pattern differs between sides. That is a strong argument against a single undifferentiated whole-image representation for Lynx. In this workspace, it points toward side-aware or orientation-aware multiviews rather than generic extra augmentations.

## Key Takeaways

- Lynx identification is driven by coat pattern, not just coarse shape.
- Left and right flanks are not interchangeable.
- Side-aware evidence should help more than generic vertical-flip style invariance.
- Multiview for Lynx should be organized around viewpoint and visible flank, not around adding more near-duplicate crops.

## Evidence Or Claims Worth Testing

- For Lynx, `raw + crop_black` is weaker than side-aware multiview if you can get reliable flank/orientation views.
- Orientation metadata can gate multiview pooling or retrieval without forcing full canonicalization.
- A left-view and right-view embedding bank may be more useful than one pooled embedding bank.

## Connections

- Related experiments: `experiments/01-baseline/002-baseline-miew/`, `experiments/02-preprocessing/002-lynx-crop-black-ablation/`, `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/`
- Related working-knowledge entries: `docs/concepts/working-knowledge.md` LynxID2025 entries

## Action For This Workspace

- Default to adopt / test / ignore: `test`
- Concrete follow-up: try a Lynx sweep that keeps raw Miew as the anchor and adds side-aware retrieval or side-conditioned multiviews before revisiting plain `crop_black`.

## Confidence And Limits

- Confidence: `medium`
- Main limitation: this is an operational monitoring source, not an AnimalCLEF benchmark paper with directly comparable ARI numbers.

## Raw Notes

- The operational recommendation to photograph both flanks is enough to justify side-specific Lynx experiments.
- It also explains why plain `crop_black` alone may be too weak: it suppresses background but does not solve left/right appearance mismatch.
