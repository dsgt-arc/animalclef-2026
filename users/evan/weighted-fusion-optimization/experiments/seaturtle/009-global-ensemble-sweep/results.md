# Results: 009-global-ensemble-sweep

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

Global-model diversity materially helps on SeaTurtle: `miew+mega` is the best global setup in completed runs.

**Verdict**: confirmed

## Observations

### Quantitative (vs `001` baseline)

| Config Key | Job ID | ARI | Pairwise F1 | B-cubed F1 | Delta ARI | Pred Clusters | `test_local_pairs` |
|-----------|--------|-----|-------------|------------|-----------|---------------|--------------------|
| `miew-only` | `26464` | 0.654685 | 0.655684 | 0.833681 | +0.000000 | 256 | 6786 |
| `mega-only` | `26465` | 0.690144 | 0.690972 | 0.844804 | +0.035459 | 233 | 9324 |
| `miew-mega` | `26459` | 0.725827 | 0.726736 | 0.859681 | +0.071142 | 188 | 9445 |

### Qualitative

- `miew-mega` gives a strong quality jump and reduces predicted cluster fragmentation.
- `mega-only` already outperforms `miew-only`, suggesting global descriptor quality is a key driver for SeaTurtle.

## Analysis

Global ensemble is one of the two strongest gains (with calibration density). This should be part of the next combined champion config.

### Confounders

- Single-seed measurement.
- Increased local shortlist size in stronger-global variants is a downstream effect of retrieval scoring changes.

## Artifacts

| Type | Location |
|------|----------|
| Sweep logs | `experiments/seaturtle/009-global-ensemble-sweep/artifacts/slurm-26459_*.out` |
| Variant outputs | `experiments/seaturtle/009-global-ensemble-sweep/artifacts/*/summary.json` |
| Best diagnostics | `experiments/seaturtle/009-global-ensemble-sweep/artifacts/miew-mega/SeaTurtleID2022/diagnostics.json` |
| Parent Job ID | `26459` |
| Variant run Job IDs | `26464`, `26465`, `26459` |

## Next Steps

- [x] Promote `miew+mega` as preferred global setup.
- [ ] Combine with `007 p24-c800` and run multi-seed validation.

**Leads to**: combined top candidate experiment
