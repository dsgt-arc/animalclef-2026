# Reference: SeaTurtleID2022 Body Parts and Background Leakage

**Source**: Adam et al., "SeaTurtleID2022: A Long-Span Dataset for Reliable Sea Turtle Re-Identification" (WACV 2024), https://openaccess.thecvf.com/content/WACV2024/html/Adam_SeaTurtleID2022_A_Long-Span_Dataset_for_Reliable_Sea_Turtle_Re-Identification_WACV_2024_paper.html
**Date Captured**: 2026-03-16
**Type**: paper
**Why It Matters Here**: This is the most directly relevant source for SeaTurtleID2022-specific multiview ideas in the AnimalCLEF stack.

## Summary

The paper introduces SeaTurtleID2022 and explicitly provides body-part segmentation masks for multiple turtle regions. It also documents that background leakage can inflate apparent performance, which matters for deciding whether to mix raw and masked/global views. The paper reports strong accuracy from head-instance segmentation, which suggests that part-specific views are likely better than a single whole-image representation.

## Key Takeaways

- SeaTurtleID2022 includes supervision for body parts rather than only whole-turtle crops.
- Head-focused views are strong enough to be competitive on their own.
- Background can leak identity shortcuts, so raw-only retrieval is not always the right target.
- For turtles, part-specific and background-suppressed views are plausible complements rather than redundant copies.

## Evidence Or Claims Worth Testing

- A two-view turtle retrieval stack should test a raw/global view against a masked or part-focused view instead of only adding TTA.
- A turtle-specific head or carapace crop is a better multiview candidate than a generic extra full-frame view.
- If raw view remains useful, average pooling is a better first try than max pooling because the source paper highlights nuisance background effects.

## Connections

- Related experiments: `experiments/01-baseline/001-baseline-megadescriptor/`
- Related working-knowledge entries: `docs/concepts/working-knowledge.md` SeaTurtleID2022 row

## Action For This Workspace

- Default to adopt / test / ignore: `test`
- Concrete follow-up: add a SeaTurtle multiview sweep with `none` plus one background-suppressed or part-focused view, starting with simple average pooling.

## Confidence And Limits

- Confidence: `high`
- Main limitation: the workspace does not yet have a turtle-specific part-cropping path, so the strongest ideas here need some code or segmentation plumbing.

## Raw Notes

- The paper text states SeaTurtleID2022 provides body-part segmentation masks.
- The same paper discusses background leakage and redacted-background evaluation, which is directly relevant to deciding whether to keep a raw view in the pool.
- The paper reports a strong head-instance-segmentation result, which makes head-first turtle multiviews the highest-priority part-based follow-up.
