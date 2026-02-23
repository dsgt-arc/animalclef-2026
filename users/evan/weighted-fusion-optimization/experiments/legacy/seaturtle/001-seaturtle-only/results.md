# Results: 001-seaturtle-only

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

SeaTurtle baseline completed successfully after the Kornia tiny-image fix and is now the reference point for all SeaTurtle sweeps.

**Verdict**: confirmed

## Observations

### Quantitative

| Config | Job ID | ARI | Pairwise F1 | B-cubed F1 | Alpha | Agglo Thr | Pred Clusters | Singletons |
|--------|--------|-----|-------------|------------|-------|-----------|---------------|------------|
| baseline (`k=200`, `b=50`, mutual) | `26458` | 0.654685 | 0.655684 | 0.833681 | 0.288 | 0.16 | 256 | 122 |

### Qualitative

- This run is stable and reproducible after the extraction guard in `src/animalclef_pipeline/local_kornia.py`.
- Cluster fragmentation is moderate (122 singleton clusters out of 256 total clusters on 500 SeaTurtle test images).

## Analysis

This is a solid baseline for SeaTurtle and a reliable anchor for delta comparisons across all sweeps.

### Confounders

- First attempt (`26451`) failed before the Kornia fix; do not use it for comparison.
- Submission is partial-debug by design (`SeaTurtleID2022` only), so many rows are `cluster_error_*` for other datasets.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/seaturtle/001-seaturtle-only/artifacts/slurm-26458.out` |
| Failed pre-fix log | `experiments/seaturtle/001-seaturtle-only/artifacts/slurm-26451.out` |
| Run log | `experiments/seaturtle/001-seaturtle-only/artifacts/run-26458.log` |
| Summary | `experiments/seaturtle/001-seaturtle-only/artifacts/summary.json` |
| Diagnostics | `experiments/seaturtle/001-seaturtle-only/artifacts/SeaTurtleID2022/diagnostics.json` |
| Clusters | `experiments/seaturtle/001-seaturtle-only/artifacts/SeaTurtleID2022/clusters.csv` |
| Submission | `experiments/seaturtle/001-seaturtle-only/artifacts/submission.csv` |
| Job IDs | `26451` (failed pre-fix), `26458` (completed) |

## Next Steps

- [x] Use this run as baseline for 005/007/008/009/010 sweeps.
- [ ] Keep this config as fallback candidate while testing combined best settings.

**Leads to**: `005-retrieval-graph-sweep`, `007-calibration-density-sweep`, `009-global-ensemble-sweep`
