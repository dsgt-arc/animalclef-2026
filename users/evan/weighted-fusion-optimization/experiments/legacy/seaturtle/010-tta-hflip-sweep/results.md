# Results: 010-tta-hflip-sweep

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

Within this sweep, horizontal-flip TTA improved over `tta-off`, but both variants trailed the `001` baseline ARI.

**Verdict**: inconclusive

## Observations

### Quantitative

| Config Key | Job ID | ARI | Pairwise F1 | B-cubed F1 | Delta vs `001` ARI |
|-----------|--------|-----|-------------|------------|--------------------|
| `tta-off` | `26470` | 0.601278 | 0.602620 | 0.817079 | -0.053407 |
| `tta-hflip` | `26463` | 0.634624 | 0.635821 | 0.838666 | -0.020061 |

### Qualitative

- `tta-hflip` improved over `tta-off` in this sweep (`+0.033346` ARI).
- Despite the improvement, both remain below the stronger baseline from `001`.

## Analysis

TTA may still help, but this sweep was not an apples-to-apples test against `001` because `001` and `010` configs are not fully identical (many params in `010` rely on defaults rather than explicit `001` values).

### Confounders

- Config mismatch risk between `001` and `010` outside `tta_hflip` field.
- Single seed only.

## Artifacts

| Type | Location |
|------|----------|
| Sweep logs | `experiments/seaturtle/010-tta-hflip-sweep/artifacts/slurm-26463_*.out` |
| Variant outputs | `experiments/seaturtle/010-tta-hflip-sweep/artifacts/*/summary.json` |
| TTA-on diagnostics | `experiments/seaturtle/010-tta-hflip-sweep/artifacts/tta-hflip/SeaTurtleID2022/diagnostics.json` |
| Parent Job ID | `26463` |
| Variant run Job IDs | `26470`, `26463` |

## Next Steps

- [ ] Re-run strict TTA A/B using a config cloned from `001` with only `global.tta_hflip` toggled.
- [ ] Keep `tta_hflip` out of final default until strict A/B confirms gain.

**Leads to**: clean TTA validation experiment
