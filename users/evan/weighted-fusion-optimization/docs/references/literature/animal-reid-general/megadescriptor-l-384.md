# Reference: MegaDescriptor-L-384 Model Card and WildlifeDatasets Paper

**Source**:
- https://huggingface.co/BVRA/MegaDescriptor-L-384
- https://openaccess.thecvf.com/content/WACV2024/html/Cermak_WildlifeDatasets_An_Open-Source_Toolkit_for_Animal_Re-Identification_WACV_2024_paper.html
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: MegaDescriptor is the other first-class global backbone in this repo and remains a strong cross-species animal re-identification prior.

## Summary

MegaDescriptor-L-384 is a Swin-L backbone supervised on animal re-identification datasets and released through the WildlifeDatasets ecosystem. The associated WACV 2024 paper positions MegaDescriptor as a broad animal re-identification foundation model that outperformed CLIP and DINOv2 across their benchmark suite. In this workspace, MegaDescriptor is weaker than Miew on Lynx but still relevant as a complementary global or fusion channel because it is animal-specific and broadly strong.

## Key Takeaways

- MegaDescriptor is animal re-identification specific, not generic SSL.
- The released `L-384` model is much larger than MiewID at `228.8M` parameters and `384 x 384` input size.
- The WildlifeDatasets paper reports that MegaDescriptor outperformed CLIP and DINOv2 across their evaluation suite.
- MegaDescriptor remains a credible challenger or complementary channel even when it loses as a single Lynx backbone.

## Evidence Or Claims Worth Testing

- MegaDescriptor should be treated as a secondary/global-fusion candidate for Lynx rather than discarded entirely because raw Miew wins the current single-backbone comparison.
- If a generic foundation model like DINOv3 is tested, it should be compared against MegaDescriptor as the animal-specific large-model baseline, not just against Miew.
- A `Miew + Mega` global fusion ablation is higher-confidence than replacing both with a generic SSL model immediately.

## Connections

- Related experiments: [experiments/01-baseline/001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor), [experiments/02-preprocessing/002-lynx-crop-black-ablation](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/002-lynx-crop-black-ablation)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test as a complementary channel, not as the Lynx default.
- Concrete follow-up: after the current Miew-centered Lynx bakeoff, consider a small `Miew + Mega` dual-global experiment before a heavier new-backbone integration.

## Confidence And Limits

- Confidence: high
- Main limitation: the public MegaDescriptor evidence is broad animal re-identification evidence, not LynxID2025-specific ARI evidence.

## Raw Notes

- The model card states MegaDescriptor-L-384 is a Swin-L model supervised on animal re-identification datasets.
- The WACV 2024 paper reports MegaDescriptor outperformed CLIP and DINOv2 on their benchmark.
