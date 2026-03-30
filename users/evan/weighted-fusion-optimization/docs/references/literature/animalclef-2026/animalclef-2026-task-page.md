# Reference: AnimalCLEF 2026 Task Page

**Source**: https://www.imageclef.org/AnimalCLEF2026
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: This is the official 2026 competition source for the metric, allowed use of external data, and the exact public challenge scope.

## Summary

The official AnimalCLEF 2026 task page defines the public challenge as ARI-scored clustering over loggerhead sea turtles and Texas horned lizards. It explicitly allows external data or metadata, but only if each external-data run is paired with an equivalent run using only the provided data. The page also points participants to WildlifeReID-10k and the WildlifeDatasets package as acceptable pretraining sources.

## Key Takeaways

- AnimalCLEF 2026 is explicitly ARI-first, not an open-set GeoMean or rank-based retrieval task.
- External data is allowed, but only with a matched no-external-data comparison run.
- The official 2026 public scoring scope is SeaTurtle plus TexasHornedLizards, not LynxID2025.
- The organizers explicitly point participants to WildlifeReID-10k and WildlifeDatasets for extra re-identification data.

## Evidence Or Claims Worth Testing

- Lynx transfer work is competition-legal as long as the final reported external-data run has a no-external-data counterpart.
- Since ARI is the official metric, shortlist, fusion, and clustering choices must be selected by ARI rather than by open-set thresholds or rank-1 accuracy.

## Connections

- Related experiments: [experiments/01-baseline/002-baseline-miew](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew), [experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt as competition contract.
- Concrete follow-up: keep external-data Lynx work clearly separated as a transfer track, and always maintain a no-external-data ARI baseline for any promoted 2026 run.

## Confidence And Limits

- Confidence: high
- Main limitation: the task page describes the public challenge scope, not the full internal workspace benchmark suite.

## Raw Notes

- The page states that performance is evaluated with Adjusted Rand Index.
- The page states that participants may use any re-identification dataset from the WildlifeDatasets package.
- The page states that using additional data or metadata is permitted if an equivalent run without external data is also submitted.
