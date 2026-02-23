# Results: 005-retrieval-graph-sweep

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

Increasing retrieval breadth (`b`, `k`, or union KNN) did not improve SeaTurtle validation metrics; conservative retrieval remained best.

**Verdict**: rejected

## Observations

### Quantitative (vs `001` baseline)

| Config Key | Job ID | ARI | Pairwise F1 | B-cubed F1 | Delta ARI | `test_local_pairs` | Pred Clusters |
|-----------|--------|-----|-------------|------------|-----------|--------------------|---------------|
| `b050-k200-mutual` | `26466` | 0.654685 | 0.655684 | 0.833681 | +0.000000 | 6786 | 256 |
| `b100-k200-mutual` | `26467` | 0.642333 | 0.643423 | 0.829921 | -0.012352 | 14071 | 243 |
| `b150-k200-mutual` | `26468` | 0.654685 | 0.655684 | 0.833681 | +0.000000 | 22141 | 259 |
| `b100-k300-mutual` | `26469` | 0.606393 | 0.607595 | 0.817500 | -0.048292 | 14993 | 249 |
| `b100-k300-union` | `26460` | 0.607362 | 0.608558 | 0.818387 | -0.047324 | 35007 | 249 |

### Qualitative

- `b=50, k=200, mutual=true` is Pareto-favorable: best quality at much lower local pair count.
- `b=150` tied ARI with baseline but was much more expensive (`22141` vs `6786` local pairs).
- `k=300` variants degraded strongly while increasing compute.

## Analysis

For SeaTurtle, wider retrieval graph construction did not translate into better clustering on validation and mostly added cost.

### Confounders

- Single seed (`42`) only.
- Partial-debug submission format still contains non-SeaTurtle fallback rows.

## Artifacts

| Type | Location |
|------|----------|
| Sweep logs | `experiments/seaturtle/005-retrieval-graph-sweep/artifacts/slurm-26460_*.out` |
| Variant outputs | `experiments/seaturtle/005-retrieval-graph-sweep/artifacts/*/summary.json` |
| Best diagnostics | `experiments/seaturtle/005-retrieval-graph-sweep/artifacts/b050-k200-mutual/SeaTurtleID2022/diagnostics.json` |
| Best clusters | `experiments/seaturtle/005-retrieval-graph-sweep/artifacts/b050-k200-mutual/SeaTurtleID2022/clusters.csv` |
| Parent Job ID | `26460` |
| Variant run Job IDs | `26466`, `26467`, `26468`, `26469`, `26460` |

## Next Steps

- [x] Keep `k=200, b=50, mutual=true` as retrieval default.
- [ ] Re-check retrieval only if combined with major feature/fusion changes.

**Leads to**: focus on calibration density and global ensemble, not retrieval breadth
