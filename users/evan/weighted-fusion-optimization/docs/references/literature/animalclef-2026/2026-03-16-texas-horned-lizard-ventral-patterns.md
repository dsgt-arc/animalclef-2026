# Reference: Texas Horned Lizard Ventral Pattern Stability

**Source**: Biffi et al., "Identification of Individual Texas Horned Lizards (Phrynosoma cornutum) Using Genotypes and Ventral Spot Patterns" (Ecology and Evolution, 2025), https://pmc.ncbi.nlm.nih.gov/articles/PMC11932728/
**Date Captured**: 2026-03-16
**Type**: paper
**Why It Matters Here**: This is the closest challenge-species evidence for what identity cues might exist in Texas horned lizards.

## Summary

The paper validates photo identification for Texas horned lizards and reports that ventral spot patterns are unique, stable across years, and usable for long-term re-identification. It also reports 94% exact-match accuracy from HotSpotter and near-100% when a human reviews the top-10 candidates. That suggests lizard multiviews should focus on pattern-bearing surfaces, not just whole-body silhouette. In this workspace, the limitation is that TexasHornedLizards has no local labels and the challenge imagery may not expose the same ventral region consistently.

## Key Takeaways

- Texas horned lizards have stable natural markings suitable for re-identification.
- The identity signal emphasized in the literature is ventral spot pattern, not generic dorsal outline.
- Multiview could help if the benchmark contains both pattern-rich and context-rich views.
- This species should be treated as high-uncertainty for unsupervised transfer because there is no local ARI supervision.

## Evidence Or Claims Worth Testing

- If challenge images visibly include ventral surfaces, a ventral-focused crop should be the first lizard multiview to test.
- If images are mostly dorsal, a generic extra raw/global view may not be the right investment.
- Any Texas multiview experiment should be low-priority and judged by retrieval diagnostics or submission behavior, not local ARI.

## Connections

- Related experiments: `experiments/01-baseline/001-baseline-megadescriptor/`, `experiments/01-baseline/002-baseline-miew/`
- Related working-knowledge entries: `docs/concepts/working-knowledge.md` TexasHornedLizards row

## Action For This Workspace

- Default to adopt / test / ignore: `ignore` for now
- Concrete follow-up: inspect the actual TexasHornedLizards imagery first; only create a multiview sweep if the photos visibly expose a repeatable ventral or other pattern-rich region.

## Confidence And Limits

- Confidence: `low`
- Main limitation: the source is species-relevant, but the workspace has no local labels and may not share the same image viewpoints.

## Raw Notes

- The paper reports strong identification accuracy using ventral spot imagery with HotSpotter plus top-10 human review.
- This is useful as a cue-source hypothesis, not as immediate evidence that a challenge multiview will work.
