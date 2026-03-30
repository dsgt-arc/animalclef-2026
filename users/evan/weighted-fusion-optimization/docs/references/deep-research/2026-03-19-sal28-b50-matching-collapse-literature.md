# Reference: Why `SAL-28` B50 Salamander Matching Collapsed

**Source**:
- WildFusion paper: https://arxiv.org/abs/2408.12934
- AnimalCLEF 2025 first place: https://ceur-ws.org/Vol-4038/paper_251.pdf
- AnimalCLEF 2025 second place: https://ceur-ws.org/Vol-4038/paper_253.pdf
- Species-Agnostic Patterned Animal Re-identification by Aggregating Deep Local Features: https://link.springer.com/article/10.1007/s11263-024-02071-1
- Performance of different automatic photographic identification software for larvae and adults of the European fire salamander: https://pmc.ncbi.nlm.nih.gov/articles/PMC10994360/
- Individual identification of endangered amphibians using deep learning and smartphone images: case study of the Japanese giant salamander: https://www.nature.com/articles/s41598-023-40814-1
**Date Captured**: 2026-03-19
**Type**: deep-research
**Why It Matters Here**: `SAL-28` asked whether a multi-threshold and soft-confidence route could rescue Salamander local matching at `k=50`, `b=50`; the literature helps explain why that was the wrong regime for this idea.

## Summary

The strong prior from AnimalCLEF 2025 and broader patterned-animal re-identification literature is not "add more thresholds to one weak matcher." It is "protect candidate recall first, focus the image region with segmentation or targeted cropping, then apply local verification and calibrated fusion." Salamander-specific literature adds the same warning from another angle: adult field photos get much harder when pose, background, reflection, and capture conditions are uncontrolled, so region selection and standardization matter more than small score-shaping tweaks.

`SAL-28` failed in exactly the regime the literature would predict is fragile. The reviewed route surface kept a single raw-A0 ALIKED-LightGlue channel on a low-budget `B=50` branch, and the fold-`0` artifacts show a much weaker candidate graph than the earlier B50 control. Under those conditions, threshold ladders and `sum_confidence` / `mean_confidence` are mostly reshaping an already-starved edge set instead of adding genuinely new evidence.

## Key Takeaways

- Strong systems use coarse-to-fine retrieval and local verification. They do not expect local score calibration or threshold families to recover true matches that were never shortlisted.
- Segmentation or targeted cropping is repeatedly important for patterned animals because it suppresses background leakage and concentrates the matcher on the biologically stable region.
- Salamander-like adult field images are especially sensitive to non-standard capture conditions. Background, pose, movement, reflections, and uncontrolled framing reduce the reliability of photo-matching software.
- Threshold ladders on a single matcher are likely to be highly collinear. Real gains usually come from better regions, better candidate recall, or genuinely different local evidence sources.
- Calibrated fusion helps when the channels are already informative. It is not a substitute for a healthy candidate graph.

## Evidence Or Claims Worth Testing

- Re-run the older `k050_b050` single-channel control on current code and compare graph statistics directly with `SAL-28` base. The artifact gap suggests the branch changed before threshold family mattered.
- If threshold modernization is retried, run it only on a stronger Salamander route such as `k300_b300` or a square-pad / segmented branch.
- Prefer region changes over score-shaping changes for Salamander locals: body-masked or square-pad local views, or spot-focused branches, are more literature-aligned than `multi_soft` on raw A0.
- Use pair benchmark diagnostics before grouped CV to check whether extra threshold and confidence channels contribute non-collinear signal or only duplicate the base ALIKED-LightGlue score.

## Connections

- Related experiments:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/results.md)
- Related working-knowledge entries:
  - [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: ignore the current `SAL-28` `B=50` threshold-modernization route as a default branch. It is a reviewed negative result.
- Concrete follow-up: first isolate why the `SAL-28` candidate graph is much weaker than the older B50 control. After that, if threshold modernization is still interesting, retry it only on a higher-recall or better-preprocessed Salamander branch and gate it with pair-benchmark evidence before spending grouped-CV budget.

## Confidence And Limits

- Confidence: high
- Main limitation: these sources support the diagnosis at the level of pipeline design and failure mode, not as a proof that any one specific Salamander config will win on AnimalCLEF 2026 ARI.

## Raw Notes

- WildFusion reports that local-only matching can be strong and that calibrated fusion improves further, but that result assumes informative local scores and does not argue for low-recall shortlist budgets.
- The ALFRE-ID IJCV paper explicitly structures the pipeline as segmentation -> feature extraction -> candidate selection -> geometric verification and ranking.
- The 2025 second-place AnimalCLEF paper used Salamander-specific orientation handling and moderate cropping that preserves key anatomical regions.
- The European fire salamander paper found that standardized capture conditions matter strongly; adult field photos are much harder than controlled larval photos.
- The Japanese giant salamander paper reinforces the region-selection point by focusing on head spot patterns and cropping to remove background.
