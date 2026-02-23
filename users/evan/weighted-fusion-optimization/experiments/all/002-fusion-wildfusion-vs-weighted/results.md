# Results: 002-fusion-wildfusion-vs-weighted

**Date Completed**: 2026-02-22  
**Author**: evan

## Summary

Weighted fusion (`powell_linear`) improved validation ARI on 2/3 labeled datasets versus multi-channel equal averaging, and strongly improved Lynx + Salamander, but regressed SeaTurtle and roughly doubled total runtime versus equal-average multi-channel.

**Verdict**: confirmed (with caveats on SeaTurtle and runtime)

## Per-Dataset ARI Table

Values are `val.ari_selected` from each run's `summary.json`.

| Run Key | Lynx ARI | Salamander ARI | SeaTurtle ARI | Macro ARI (3 labeled) | Notes |
|---------|----------|----------------|---------------|-----------------------|-------|
| wildfusion-base | 0.1256 | 0.1263 | 0.6655 | 0.3058 | Single WT local channel (`wt_aliked_lg`) + MegaDescriptor global |
| wildfusion-average-multi | 0.1834 | 0.2424 | 0.7230 | 0.3829 | 5 local channels, equal averaging |
| weighted-bagging-multi | 0.2639 | 0.3599 | 0.6730 | 0.4323 | Same 5 channels, Powell weights + optimized alpha |

## Fusion Diagnostics

`#Singletons` is computed from each dataset `clusters.csv` (test split).

| Run Key | Dataset | alpha | Top Weights | Pairwise F1 | #Singletons |
|---------|---------|-------|-------------|-------------|-------------|
| wildfusion-base | LynxID2025 | 0.500 | `wt_aliked_lg=1.0` | 0.1384 | 40 |
| wildfusion-base | SalamanderID2025 | 0.500 | `wt_aliked_lg=1.0` | 0.1291 | 358 |
| wildfusion-base | SeaTurtleID2022 | 0.500 | `wt_aliked_lg=1.0` | 0.6667 | 62 |
| wildfusion-average-multi | LynxID2025 | 0.500 | uniform 0.2 over 5 channels | 0.1892 | 52 |
| wildfusion-average-multi | SalamanderID2025 | 0.500 | uniform 0.2 over 5 channels | 0.2441 | 517 |
| wildfusion-average-multi | SeaTurtleID2022 | 0.500 | uniform 0.2 over 5 channels | 0.7239 | 121 |
| weighted-bagging-multi | LynxID2025 | 0.7348 | `wt_disk_lg=0.528`, `wt_aliked_lg=0.220`, `kornia_keynet_adalam=0.105` | 0.2690 | 49 |
| weighted-bagging-multi | SalamanderID2025 | 0.4662 | `wt_disk_lg=0.586`, `wt_superpoint_lg=0.199`, `wt_aliked_lg=0.138` | 0.3609 | 485 |
| weighted-bagging-multi | SeaTurtleID2022 | 0.7514 | `kornia_keynet_adalam=0.535`, `wt_superpoint_lg=0.276`, `wt_aliked_lg=0.101` | 0.6742 | 85 |

## Cluster Structure Check (Why So Many Salamander Clusters)

`SalamanderID2025` has very high singleton rates in all three runs:

| Run Key | #Clusters | #Singletons | Singleton Rate |
|---------|-----------|-------------|----------------|
| wildfusion-base | 448 | 358 | 79.91% |
| wildfusion-average-multi | 568 | 517 | 91.02% |
| weighted-bagging-multi | 558 | 485 | 86.92% |

Additional graph sanity check (from `test_knn_indices.npy` with mutual-KNN edges):

- `SalamanderID2025` KNN graph connected components were only 2, 3, and 3 (base/average/weighted respectively).
- Therefore, the high cluster count is not primarily due to disconnected retrieval graph components.
- The over-segmentation is mainly from conservative merge decisions after fusion (high precision, relatively low recall), especially in multi-channel settings.

## Analysis

1. Against the stated hypothesis, weighted fusion is directionally successful but not universal.
   - Versus `wildfusion-average-multi`, weighted gains: Lynx `+0.0805`, Salamander `+0.1175`, SeaTurtle `-0.0500`.
   - Versus `wildfusion-base`, weighted improves all three labeled datasets.
2. Salamander behavior is still over-segmented in all variants.
   - Weighted reduces singleton burden versus equal-average multi-channel (517 to 485), but remains far above base.
   - Validation metrics on Salamander still improve strongly under weighted fusion (`ARI 0.3599`, `pairwise_f1 0.3609`), so this is a precision/recall tradeoff, not a simple failure.
3. SeaTurtle is the main regression case for weighted fusion.
   - Equal-average multi-channel remains best there (`ARI 0.7230` vs `0.6730` weighted).
   - Learned weights were SeaTurtle-specific and Kornia-heavy, suggesting dataset-specific fusion policy may be preferable to a single global fusion rule.
4. Runtime cost is substantial.
   - Total walltime by SLURM task: `wildfusion-base=991s` (16m31s), `wildfusion-average-multi=3225s` (53m45s), `weighted-bagging-multi=6418s` (1h46m58s).
   - Weighted validation stages are the main cost driver (Powell optimization + threshold tuning loops).
5. Reporting caveat:
   - In weighted runs, `val.ari_agglo_tuned` can differ from `val.ari_selected`; comparisons in this report use `ari_selected` because it reflects the final selected clustering used in the run.

## Alignment With AnimalCLEF 2025 `paper_253` (Webmaking, 2nd Place)

Reference: https://ceur-ws.org/Vol-4038/paper_253.pdf

This experiment is broadly aligned with the WildFusion stage in `paper_253`, but it is not an exact reproduction of their final meta-algorithm:

1. Strong alignment (method family):
   - Both use global retrieval + local verification channels.
   - Both use isotonic calibration before linear fusion.
   - Both rely on species-specific behavior (you via per-dataset tuning; `paper_253` via per-species thresholds/cascade decisions).
2. Key differences from `paper_253`:
   - `paper_253` explicitly reports a 3-stage open-set cascade: WildFusion -> XGBoost -> Dual-backbone ArcFace; this experiment evaluates only fusion variants inside the clustering pipeline.
   - `paper_253` WildFusion shortlist is `k=300` query-to-gallery candidates; here retrieval is graph-based with `k=200`, `b=50`, mutual-KNN for clustering.
   - `paper_253` local set includes SuperPoint/ALIKE/DISK/SIFT-LightGlue + LoFTR; this experiment uses SuperPoint/ALIKED/DISK (wildlife-tools) + Kornia DISK/KeyNet+AdaLAM, without SIFT/LoFTR.
   - `paper_253` is optimized for open-set `new_individual` decisions (BAKS/BAUS geometric mean), while this experiment is optimized for clustering quality (ARI, pairwise F1, B-cubed F1).
3. Practical consistency of outcomes:
   - `paper_253` reports large gains when adding WildFusion over a global-only baseline; this experiment also shows large gains from moving from base fusion to richer multi-channel fusion.
   - Weighted fusion (`powell_linear`) is a reasonable extension of their linear calibrated fusion idea for clustering, with clear Lynx/Salamander gains but SeaTurtle regression in this run.
4. Important clarification:
   - `paper_253` is the 2025 **second-place** method (private 67.42%), not the first-place winner.

## Reproducibility

- SLURM array submission: `experiments/all/002-fusion-wildfusion-vs-weighted/train.sbatch` with array `0-2`
- Array/job mapping observed in logs:
  - Task `0` -> `Config key: wildfusion-base` -> job `26572`
  - Task `1` -> `Config key: wildfusion-average-multi` -> job `26574`
  - Task `2` -> `Config key: weighted-bagging-multi` -> job `26565`
- Output roots:
  - `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/wildfusion-base`
  - `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/wildfusion-average-multi`
  - `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/weighted-bagging-multi`

## Artifacts

| Type | Location |
|------|----------|
| SLURM logs | `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/slurm-26565_*.out` |
| Per-run logs | `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/*/run-*.log` |
| Per-run summaries | `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/*/summary.json` |
| Per-dataset diagnostics | `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/*/*/diagnostics.json` |
| Test cluster outputs | `experiments/all/002-fusion-wildfusion-vs-weighted/artifacts/*/*/clusters.csv` |

## Next Steps

- [ ] Run a SeaTurtle-specific fusion policy ablation (`equal_average` fallback or constrained Powell weights).
- [ ] Add a Salamander anti-oversegmentation ablation (threshold/objective regularization against singleton inflation).
- [ ] Store and compare both `ari_selected` and `ari_agglo_tuned` explicitly in downstream aggregate reports to avoid misinterpretation.
