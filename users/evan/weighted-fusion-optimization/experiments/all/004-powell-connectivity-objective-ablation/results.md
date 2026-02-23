# Results: 004-powell-connectivity-objective-ablation

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

Connectivity-aware Powell objective (`use_connectivity_in_objective=true`) did **not** improve Salamander validation quality in this A/B; final validation metrics and final test clusters were identical to baseline, while optimization runtime increased.

**Verdict**: rejected

## Run Matrix

| Run Key | use_connectivity_in_objective | Status | Log |
|---------|-------------------------------|--------|-----|
| baseline-no-connectivity | false | completed (job `26590`; prior attempt `26589` failed on `node01` with GPU ECC) | `experiments/all/004-powell-connectivity-objective-ablation/artifacts/baseline-no-connectivity/run-26590.log` |
| connectivity-aware | true | completed (job `26588`, array task `1`, `node03`) | `experiments/all/004-powell-connectivity-objective-ablation/artifacts/connectivity-aware/run-26588.log` |

## Salamander Metrics

| Run Key | Val ARI | Val Pairwise F1 | Val Pairwise Recall | Val B-cubed F1 | Alpha | Agglo Thr |
|---------|---------|------------------|---------------------|----------------|-------|-----------|
| baseline-no-connectivity | 0.3207616 | 0.3275862 | 0.2753623 | 0.6977174 | 0.95 | 0.10 |
| connectivity-aware | 0.3207616 | 0.3275862 | 0.2753623 | 0.6977174 | 0.95 | 0.10 |

Notes:
- `ari_agglo_tuned` differed (`0.3033453` baseline vs `0.3207616` connectivity-aware), but selection logic still chose the same final ARI (`ari_selected`) and the same final threshold (`0.10`) in both runs.

## Test Fragmentation

| Run Key | #Test Images | #Clusters | #Singletons | Singleton Ratio | Largest Cluster |
|---------|--------------|-----------|-------------|-----------------|-----------------|
| baseline-no-connectivity | 689 | 338 | 245 | 0.7249 | 57 |
| connectivity-aware | 689 | 338 | 245 | 0.7249 | 57 |

## Learned Weights

| Run Key | Weights |
|---------|---------|
| baseline-no-connectivity | `wt_superpoint_lg=0.3333333`, `wt_aliked_lg=0.3333333`, `wt_disk_lg=0.3333333` |
| connectivity-aware | `wt_superpoint_lg=0.3333333`, `wt_aliked_lg=0.3333333`, `wt_disk_lg=0.3333333` |

## Runtime Comparison

| Run Key | Fusion Weight Optimization Time | Validation Stage Time | End-to-End Run Time (log first->last timestamp) |
|---------|---------------------------------|-----------------------|--------------------------------------------------|
| baseline-no-connectivity | 15.3s | 46.4s | 233s |
| connectivity-aware | 68.8s | 98.9s | 280s |

Connectivity-aware objective increased weight-optimization time by ~4.5x in this run without quality gains.

## Equivalence Check

- `SalamanderID2025/clusters.csv` is bit-identical between runs (`sha256: efc647876765da5dabb3f0a49f20eaebb547a2ce27c6eb65de412ba40a053812`).
- `submission.csv` is bit-identical between runs (`sha256: 3de32ce5be9e15049398c74c0cab6f1a54cbebd0966ebafa217ff97c8c7f2519`).

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/all/004-powell-connectivity-objective-ablation/artifacts/*/run-*.log` |
| Outputs | `experiments/all/004-powell-connectivity-objective-ablation/artifacts/*` |
