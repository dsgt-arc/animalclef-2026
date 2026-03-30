# Reference: CzechLynx Dataset for Eurasian Lynx Re-ID

**Source**:
- https://www.nature.com/articles/s41597-026-06853-9
- https://ceur-ws.org/Vol-4038/paper_231.pdf
**Date Captured**: 2026-03-15
**Type**: paper
**Why It Matters Here**: This is the most directly relevant recent source on Eurasian lynx re-identification data design, and it strengthens the case that background suppression and eventual pose-aware handling are real lynx levers rather than repo-specific quirks.

## Summary

The CzechLynx paper introduces a large Eurasian lynx dataset with identity labels, instance-segmentation masks, and 20-point skeletons. The AnimalCLEF 2025 overview makes this even more relevant for this repo: the competition's lynx subset came from CzechLynx, and the splits were provided by the dataset authors. So the transfer value is not just "similar species" evidence; it is direct evidence about the data family behind LynxID2025. That supports continuing to treat background handling and eventual pose-aware handling as real lynx levers instead of assuming raw global embeddings already capture the right signal.

## Key Takeaways

- CzechLynx is directly upstream of AnimalCLEF lynx evaluation data, not merely an adjacent benchmark.
- Recent lynx re-identification work treats segmentation masks as native dataset structure, not as an afterthought.
- Pose and view variation are important enough that the dataset also includes 20-point skeletons and multiple evaluation protocols.
- Synthetic variation is considered valuable for robustness, but that is a later-stage lever compared with simple preprocessing and local matching.

## Evidence Or Claims Worth Testing

- `crop_black` or stronger foreground-focused preprocessing is a plausible gain on the MiewID Lynx branch, not just on the MegaDescriptor branch.
- If cheap preprocessing and local matching saturate, pose-aware canonicalization may become a credible Lynx follow-up.

## Connections

- Related experiments: [experiments/02-preprocessing/002-lynx-crop-black-ablation](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/002-lynx-crop-black-ablation), [experiments/01-baseline/002-baseline-miew](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: keep the next Lynx run cheap and focused by testing `miewid-msv3` with `crop_black` inside a local-channel discovery sweep before considering pose-aware code or synthetic-data work.

## Confidence And Limits

- Confidence: high
- Main limitation: CzechLynx is a broader dataset resource paper, not a direct ARI-optimized clustering recipe for AnimalCLEF 2026.

## Raw Notes

- Published 2026-02-24.
- The paper reports `39,760` images, `319` individuals, segmentation masks, and `20`-point skeletons.
- The AnimalCLEF 2025 overview says "the lynx data is part of the newly released dataset, CzechLynx" and notes that the challenge splits were provided by the dataset authors.
- The strongest immediate implication for this repo is that background invariance for lynx is worth testing on the stronger Miew branch.
