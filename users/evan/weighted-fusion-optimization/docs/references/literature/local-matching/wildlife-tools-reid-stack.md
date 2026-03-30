# Reference: wildlife-tools ReID Stack

**Source**:
- https://github.com/WildlifeDatasets/wildlife-tools
- https://wildlifedatasets.github.io/wildlife-tools/
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: This workspace uses wildlife-tools directly for most local channels and for the baseline WildFusion-style retrieval-plus-calibration stack.

## Summary

The wildlife-tools README positions the library as a wildlife re-identification toolkit covering training, feature extraction, similarity calculation, retrieval, and classification. The current README highlights local feature matching through gluefactory-backed pipelines with `SuperPoint`, `ALIKED`, `DISK`, and `SIFT`, plus `LightGlue` and a more efficient `LoFTR`. It also highlights WildFusion and calibration as first-class features, which matches the architecture already implemented in this repo.

## Key Takeaways

- wildlife-tools already covers the main detector-descriptor families worth testing first in this repo.
- WildFusion and calibration are part of the intended stack, not downstream hacks.
- Because this repo already wraps wildlife-tools channels, the first round of matcher research is almost entirely `config-only`.
- LoFTR exists in the library, but should be treated as a slower specialist rather than the default first-stage search target.

## Evidence Or Claims Worth Testing

- The first broad matcher bakeoff should stay inside the existing wildlife-tools and Kornia surfaces before any new matcher integration work.
- Pair-benchmark should be used as the first filter for candidate local channels because wildlife-tools exposes many options cheaply enough to compare before full CV.
- Multi-channel fusion should only be explored after wildlife-tools single-channel ranking is stable.

## Connections

- Related experiments: [experiments/01-baseline/001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor), [experiments/01-baseline/002-baseline-miew](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt.
- Concrete follow-up: use wildlife-tools channels as the default detector-based search space and reserve code changes for only the second round of research.

## Confidence And Limits

- Confidence: high
- Main limitation: the README documents available components, not which combinations maximize ARI on AnimalCLEF 2026.

## Raw Notes

- This repo already mirrors the wildlife-tools philosophy: global retrieval, local rescoring, calibration, and fusion.
- That means the shortest path to better ARI is experiment quality, not architectural churn.

