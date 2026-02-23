# Results: 005-b050-threshold-grid-expansion

**Date Completed**: 2026-02-22
**Author**: evan

## Summary

Expanding the threshold grid from `0.10..0.90` to `0.01..0.90` did **not** recover better Salamander validation ARI and did **not** select sub-`0.10` thresholds on labeled datasets.

**Verdict**: **rejected** for the original low-end-boundary hypothesis; mixed positive effect overall (Lynx/SeaTurtle improved, Salamander slightly regressed).

## Run Matrix

| Run Key | Threshold Grid | `retrieval.b` | Status | Log |
|---------|----------------|---------------|--------|-----|
| b050-grid-default | historical (`0.10..0.90`, 33 pts) | 50 | completed | `experiments/all/005-b050-threshold-grid-expansion/artifacts/b050-grid-default/run-26593.log` |
| b050-grid-comprehensive | expanded (`0.01..0.90`, 56 pts) | 50 | completed | `experiments/all/005-b050-threshold-grid-expansion/artifacts/b050-grid-comprehensive/run-26592.log` |

## Validation Metrics

| Run Key | Dataset | Val ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | Alpha | Selected Thr |
|---------|---------|---------|-------------|-----------------|------------|-------|--------------|
| b050-grid-default | LynxID2025 | 0.2639 | 0.2690 | 0.1714 | 0.4307 | 0.7348 | 0.35 |
| b050-grid-default | SalamanderID2025 | 0.3599 | 0.3609 | 0.2258 | 0.6648 | 0.4662 | 0.20 |
| b050-grid-default | SeaTurtleID2022 | 0.6730 | 0.6742 | 0.6566 | 0.8456 | 0.7514 | 0.425 |
| b050-grid-comprehensive | LynxID2025 | 0.2850 | 0.2899 | 0.1837 | 0.4442 | 0.9500 | 0.34 |
| b050-grid-comprehensive | SalamanderID2025 | 0.3575 | 0.3585 | 0.2226 | 0.6643 | 0.6255 | 0.21 |
| b050-grid-comprehensive | SeaTurtleID2022 | 0.6848 | 0.6860 | 0.6841 | 0.8644 | 0.7309 | 0.42 |

### Delta (Comprehensive - Default)

| Dataset | Delta ARI | Delta Pairwise F1 | Delta Pairwise Recall | Delta B-cubed F1 |
|---------|-----------|-------------------|------------------------|------------------|
| LynxID2025 | +0.0211 | +0.0209 | +0.0123 | +0.0135 |
| SalamanderID2025 | -0.0023 | -0.0023 | -0.0032 | -0.0005 |
| SeaTurtleID2022 | +0.0118 | +0.0118 | +0.0275 | +0.0188 |

Macro average over labeled datasets improved (`ARI`: `0.4323 -> 0.4424`), but Salamander specifically did not.

## Boundary Audit

| Run Key | Dataset | Grid Min | Selected Thr | Hit Min Boundary? |
|---------|---------|----------|--------------|-------------------|
| b050-grid-default | LynxID2025 | 0.10 | 0.35 | No |
| b050-grid-default | SalamanderID2025 | 0.10 | 0.20 | No |
| b050-grid-default | SeaTurtleID2022 | 0.10 | 0.425 | No |
| b050-grid-default | TexasHornedLizards | 0.10 | 0.10 | Yes (no val split) |
| b050-grid-comprehensive | LynxID2025 | 0.01 | 0.34 | No |
| b050-grid-comprehensive | SalamanderID2025 | 0.01 | 0.21 | No |
| b050-grid-comprehensive | SeaTurtleID2022 | 0.01 | 0.42 | No |
| b050-grid-comprehensive | TexasHornedLizards | 0.01 | 0.01 | Yes (no val split) |

## Test Fragmentation

| Run Key | Dataset | #Test Images | #Clusters | #Singletons | Singleton Ratio | Largest Cluster |
|---------|---------|--------------|-----------|-------------|-----------------|-----------------|
| b050-grid-default | LynxID2025 | 946 | 82 | 49 | 0.0518 | 211 |
| b050-grid-default | SalamanderID2025 | 689 | 558 | 485 | 0.7039 | 7 |
| b050-grid-default | SeaTurtleID2022 | 500 | 214 | 85 | 0.1700 | 9 |
| b050-grid-default | TexasHornedLizards | 274 | 271 | 268 | 0.9781 | 2 |
| b050-grid-comprehensive | LynxID2025 | 946 | 93 | 55 | 0.0581 | 108 |
| b050-grid-comprehensive | SalamanderID2025 | 689 | 559 | 483 | 0.7010 | 6 |
| b050-grid-comprehensive | SeaTurtleID2022 | 500 | 214 | 86 | 0.1720 | 8 |
| b050-grid-comprehensive | TexasHornedLizards | 274 | 274 | 274 | 1.0000 | 1 |

Salamander remains highly fragmented in both runs (about 70% singletons, ~559 clusters for 689 images).

## Runtime

| Run Key | Dataset | Fusion Optimization Time (s) | Validation Stage Time (s) | Test Stage Time (s) |
|---------|---------|-------------------------------|---------------------------|---------------------|
| b050-grid-default | LynxID2025 | 549.4 | 910.3 | 906.2 |
| b050-grid-default | SalamanderID2025 | 1270.8 | 1613.4 | 389.2 |
| b050-grid-default | SeaTurtleID2022 | 1113.5 | 1280.4 | 231.3 |
| b050-grid-comprehensive | LynxID2025 | 891.3 | 1259.6 | 933.6 |
| b050-grid-comprehensive | SalamanderID2025 | 3129.2 | 3473.0 | 396.1 |
| b050-grid-comprehensive | SeaTurtleID2022 | 723.7 | 895.0 | 235.5 |

Run wallclock from SLURM wrapper:

| Run Key | Start | End | Wallclock |
|---------|-------|-----|-----------|
| b050-grid-default | 2026-02-22 18:04:09 EST | 2026-02-22 19:49:43 EST | 6334 s (105.6 min) |
| b050-grid-comprehensive | 2026-02-22 18:04:09 EST | 2026-02-22 20:20:55 EST | 8206 s (136.8 min) |

## Log/Artifact Audit

- No fatal exceptions were found in either run log.
- Repeated sklearn warning for Salamander validation: `connectivity matrix is 3 > 1 connected components` (expected when mutual-KNN graph is disconnected).
- Kornia extraction had small, non-fatal failure counts (SeaTurtle): `kornia_disk_adalam` failed on `1/679` images; `kornia_keynet_adalam` failed on `3/679` and `1/449` images.
- TexasHornedLizards has no calibration/validation split; all local channels were skipped at test due missing calibrators, and threshold fell back to grid minimum.

## `src/` Review Notes

- `src/animalclef_pipeline/main.py`: behavior matches artifacts. For datasets without validation labels, `agglo_thr` remains the first grid value. This explains Texas boundary hits and near-all-singleton outputs.
- `src/animalclef_pipeline/main.py` + `src/animalclef_pipeline/fusion.py`: with `fusion.use_connectivity_in_objective=false`, Powell optimizes weights without graph connectivity, but final tuning/inference uses connectivity. This objective mismatch is visible in gaps between `val.ari_agglo_tuned` and `val.ari_selected` (especially SeaTurtle/Lynx).
- `src/animalclef_pipeline/local_wildlife_tools.py` and `src/animalclef_pipeline/local_kornia.py`: API usage is consistent with wildlife-tools/Kornia docs/examples (count-based matching outputs and Adalam match index counting). No obvious implementation bug found that uniquely explains Salamander over-fragmentation.

## Next Steps

1. Run a Salamander-focused sweep with `retrieval.b=100` (keep `k=200`, `mutual_knn=true`) to increase local-match coverage on borderline pairs.
2. Re-run this experiment with `fusion.use_connectivity_in_objective=true` to align weight optimization with final clustering constraints.
3. Add a Salamander-only threshold micro-grid around observed optimum (`0.16..0.26`, step `0.01`) while keeping high-end grid coarse.
4. Record per-split graph connectivity diagnostics (`n_components`, largest component size) into `diagnostics.json` so fragmentation causes are directly visible without log parsing.
5. Add a fallback policy for no-validation datasets (Texas), e.g. dataset-specific fixed threshold, rather than defaulting to `grid[0]`.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/all/005-b050-threshold-grid-expansion/artifacts/*/run-*.log` |
| Outputs | `experiments/all/005-b050-threshold-grid-expansion/artifacts/*` |
| SLURM | `experiments/all/005-b050-threshold-grid-expansion/artifacts/slurm-*.{out,err}` |
