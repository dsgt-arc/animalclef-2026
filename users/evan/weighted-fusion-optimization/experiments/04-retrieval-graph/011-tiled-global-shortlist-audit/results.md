# Results: 011-tiled-global-shortlist-audit

**Status**: `pending`
**Date Started**: 2026-03-21
**Author**: Codex
**Decision Impact**: pending

## Summary

Initial Salamander `2x2` centered run `28610` completed the expensive retrieval audit but failed at final `summary.json` serialization, so the result is not yet decision-ready. The partial failed-run metrics were only a small gain over control: `mAP@300` `0.2128 -> 0.2162`, one-way `R@300` `0.4860 -> 0.4934`, mutual `R@300` `0.4169 -> 0.4297`, and `54` added true pairs. The shared JSON serializer fix is now in place, and clean reruns were launched as `28633_0` (`2x2`) and `28633_1` (`3x3`).

## Compare Against

- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/results.md)

## Reproducibility

- Config path: [configs/salamander-miew-squarepad.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/configs/salamander-miew-squarepad.yaml)
- Output dirs:
  - [artifacts/salamander-miew-squarepad-rrf-2x2-o025-center](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/artifacts/salamander-miew-squarepad-rrf-2x2-o025-center)
  - [artifacts/salamander-miew-squarepad-rrf-3x3-o025-center](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/artifacts/salamander-miew-squarepad-rrf-3x3-o025-center)
- Job IDs: failed initial run `28610`; clean reruns `28633_0` and `28633_1`

## Artifact Validity Checks

- Pending.

## Pipeline QA

- Pending.

## Knowledge Update

- Working-knowledge change required: pending

