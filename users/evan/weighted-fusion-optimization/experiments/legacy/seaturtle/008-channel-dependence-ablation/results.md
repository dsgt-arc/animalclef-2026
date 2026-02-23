# Results: 008-channel-dependence-ablation

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

Channel-family ablation confirms that removing whole channel groups hurts performance; full multi-channel setup remains safest.

**Verdict**: confirmed

## Observations

### Quantitative (vs `001` baseline)

| Config Key | Job ID | ARI | Pairwise F1 | B-cubed F1 | Delta ARI | Pred Clusters |
|-----------|--------|-----|-------------|------------|-----------|---------------|
| `all-channels` | `26474` | 0.654685 | 0.655684 | 0.833681 | +0.000000 | 256 |
| `no-superpoint` | `26475` | 0.654685 | 0.655684 | 0.833681 | +0.000000 | 259 |
| `no-aliked` | `26476` | 0.626653 | 0.627713 | 0.817690 | -0.028032 | 255 |
| `wildlife-only` | `26477` | 0.584776 | 0.586156 | 0.809000 | -0.069909 | 229 |
| `kornia-only` | `26462` | 0.558839 | 0.560345 | 0.801361 | -0.095846 | 236 |

### Qualitative

- Dropping all wildlife-tools or all Kornia channels causes large degradation.
- `no-superpoint` ties baseline on this split, so `wt_superpoint_lg` may be less critical for SeaTurtle than salamander.

## Analysis

The robust choice remains multi-family channels together. The only potentially removable channel for speed (pending more seeds) is `wt_superpoint_lg`.

### Confounders

- `no-superpoint` ties on single seed only; this may not hold across seeds.
- Partial-debug submission format still includes fallback rows for other datasets.

## Artifacts

| Type | Location |
|------|----------|
| Sweep logs | `experiments/seaturtle/008-channel-dependence-ablation/artifacts/slurm-26462_*.out` |
| Variant outputs | `experiments/seaturtle/008-channel-dependence-ablation/artifacts/*/summary.json` |
| Best diagnostics | `experiments/seaturtle/008-channel-dependence-ablation/artifacts/all-channels/SeaTurtleID2022/diagnostics.json` |
| Parent Job ID | `26462` |
| Variant run Job IDs | `26474`, `26475`, `26476`, `26477`, `26462` |

## Next Steps

- [x] Keep both wildlife-tools and Kornia channel families in mainline config.
- [ ] Optional: run multi-seed A/B for `all-channels` vs `no-superpoint` to test runtime-saving prune.

**Leads to**: channel-set lock-in for combined top config
