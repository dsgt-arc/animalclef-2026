# Results: 007-calibration-density-sweep

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

Calibration density had the largest positive impact seen so far; `p24-c800` is the best SeaTurtle result across completed sweeps.

**Verdict**: confirmed

## Observations

### Quantitative (vs `001` baseline)

| Config Key | Job ID | ARI | Pairwise F1 | B-cubed F1 | Delta ARI | Alpha | Agglo Thr | Pred Clusters |
|-----------|--------|-----|-------------|------------|-----------|-------|-----------|---------------|
| `p08-c420` | `26471` | 0.654685 | 0.655684 | 0.833681 | +0.000000 | 0.288 | 0.16 | 256 |
| `p16-c420` | `26472` | 0.622460 | 0.623656 | 0.818589 | -0.032225 | 0.050 | 0.10 | 236 |
| `p16-c600` | `26473` | 0.684449 | 0.685446 | 0.836222 | +0.029764 | 0.249 | 0.14 | 247 |
| `p24-c800` | `26461` | 0.741379 | 0.742297 | 0.872903 | +0.086694 | 0.728 | 0.45 | 207 |

### Qualitative

- `p24-c800` improved all key validation metrics substantially.
- The best run also reduced predicted cluster fragmentation (207 clusters, 76 singletons).

## Analysis

SeaTurtle appears highly sensitive to calibration pair density and calibration set size; this is currently the strongest optimization axis.

### Confounders

- This sweep changes more than one calibration knob at once (`positive_pairs_per_id` and cap density), so attribution is joint.
- Single-seed result; multi-seed confirmation is still needed.

## Artifacts

| Type | Location |
|------|----------|
| Sweep logs | `experiments/seaturtle/007-calibration-density-sweep/artifacts/slurm-26461_*.out` |
| Variant outputs | `experiments/seaturtle/007-calibration-density-sweep/artifacts/*/summary.json` |
| Best diagnostics | `experiments/seaturtle/007-calibration-density-sweep/artifacts/p24-c800/SeaTurtleID2022/diagnostics.json` |
| Best clusters | `experiments/seaturtle/007-calibration-density-sweep/artifacts/p24-c800/SeaTurtleID2022/clusters.csv` |
| Parent Job ID | `26461` |
| Variant run Job IDs | `26471`, `26472`, `26473`, `26461` |

## Next Steps

- [x] Promote `p24-c800` as preferred calibration setting.
- [ ] Combine `p24-c800` with top global model setup from `009`.
- [ ] Run multi-seed stability on the combined config.

**Leads to**: combined champion config (`009 miew-mega` + `007 p24-c800`)
