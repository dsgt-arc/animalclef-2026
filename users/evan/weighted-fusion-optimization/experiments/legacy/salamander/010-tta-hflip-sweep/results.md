# Results: 010-tta-hflip-sweep

**Date Completed**: 2026-02-21
**Author**: evan

## Summary

No. Horizontal-flip global TTA slightly reduced ARI and pairwise recall, with only a negligible runtime increase.

**Verdict**: rejected

## Sweep Table

| Setting | global.tta_hflip | Runtime (s) | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | Notes |
|---------|-------------------|-------------|-----|-------------|------------------|------------|-----------|-------------|-------|
| tta-off | false | 1050 | 0.3974 | 0.3978 | 0.2571 | 0.8653 | 613 | 560 | baseline |
| tta-hflip | true | 1058 | 0.3840 | 0.3844 | 0.2464 | 0.8609 | 600 | 533 | fewer singletons, lower ARI |

## Analysis

With the current implementation (simple average of base and hflip global similarities), TTA did not improve quality:

- ARI decreased by `0.0134`.
- Pairwise recall decreased by `0.0107`.
- Runtime impact was minimal (`+8s`).

It did reduce singleton count (`560` -> `533`), but this came with lower validation agreement metrics.

Recommendation:

- Keep `global.tta_hflip=false` as default.
- If TTA is revisited, consider learned weighting or confidence-aware fusion instead of equal averaging.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/010-tta-hflip-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/010-tta-hflip-sweep/artifacts/*` |
| Job IDs | `26418_0` (`tta-off`), `26418_1` (`tta-hflip`) |
