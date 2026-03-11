# Results: 002-baseline-miew-a0

**Date Completed**: 2026-03-01 (UTC, registry timestamp `2026-03-01T16:31:37.973991+00:00`)  
**Author**: evan

## Summary

Global-only MIEW baseline with connected-components clustering (`k=50`, `b=50`, mutual-kNN, no local matching, no calibration), rerun with `TexasHornedLizards` included.

Main outcomes:
- Validation remains weaker overall than experiment 001, with the largest loss on `SeaTurtleID2022`.
- `SalamanderID2025` test predictions remain extremely fragmented (648 clusters for 689 images; 97.53% singleton clusters).
- `TexasHornedLizards` is test-only (no train/val IDs locally) and also collapses into a giant test component (5 clusters total; largest cluster share 98.54%).

No direct implementation bug was found in the clustering path after inspecting:
- `src/animalclef_pipeline/cluster/components.py`
- `src/animalclef_pipeline/stages/shortlist_stage.py`
- `src/animalclef_pipeline/shortlist/mutual.py`
- `src/animalclef_pipeline/dataset_fit.py`
- `src/animalclef_pipeline/dataset_predict.py`

Behavior is consistent with current config and score distributions.

## Validation Metrics (Nested Eval Split)

Note: metrics are computed on nested eval subsets (`nested_eval_size`), not full validation pools.  
`TexasHornedLizards` has no local train/val IDs, so no validation metrics are available.

| Dataset | n_eval | ARI selected | Pairwise F1 | Pairwise Precision | Pairwise Recall | BCubed F1 | Pred Clusters | Pred Singleton Rate | Components Threshold | Cross-ID Edge Rate (val graph) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LynxID2025 | 47 | 0.1940 | 0.2359 | 0.6765 | 0.1429 | 0.3961 | 31 | 0.8065 | 0.75 | 0.8819 |
| SalamanderID2025 | 62 | 0.1747 | 0.1818 | 1.0000 | 0.1000 | 0.5576 | 54 | 0.8704 | 0.90 | 0.9627 |
| SeaTurtleID2022 | 223 | 0.5511 | 0.5586 | 1.0000 | 0.3875 | 0.6360 | 115 | 0.6696 | 0.85 | 0.7259 |

Cross-dataset aggregates (datasets with validation only):
- Macro: `ari_selected=0.3066`, `pairwise_f1=0.3254`, `bcubed_f1=0.5299`
- n_val-weighted: `ari_selected=0.4253`, `pairwise_f1=0.4369`, `bcubed_f1=0.5893`

## Test Artifact Cluster Profile (`clusters.csv`)

| Dataset | n_test | n_clusters_test | n_singletons_test | singleton_rate_test | max_cluster_size_test | largest_cluster_share_test |
|---|---:|---:|---:|---:|---:|---:|
| LynxID2025 | 946 | 81 | 77 | 0.9506 | 863 | 0.9123 |
| SalamanderID2025 | 689 | 648 | 632 | 0.9753 | 26 | 0.0377 |
| SeaTurtleID2022 | 500 | 357 | 269 | 0.7535 | 5 | 0.0100 |
| TexasHornedLizards | 274 | 5 | 4 | 0.8000 | 270 | 0.9854 |

Interpretation:
- `SalamanderID2025`: extreme over-fragmentation (almost one cluster per image).
- `SeaTurtleID2022`: strong over-splitting relative to 001.
- `LynxID2025`: still has a giant dominant component, although less extreme than 001.
- `TexasHornedLizards`: near-complete collapse into one giant component despite a few singleton clusters.

## Delta vs 001-baseline-megadescriptor (Validation)

| Dataset | Delta ARI selected | Delta Pairwise F1 | Delta BCubed F1 | Delta Pred Clusters | Delta Singleton Rate | Delta Threshold |
|---|---:|---:|---:|---:|---:|---:|
| LynxID2025 | +0.1351 | -0.0179 | -0.0991 | +18 | +0.1141 | +0.05 |
| SalamanderID2025 | -0.0123 | -0.0143 | -0.0032 | +2 | +0.0242 | +0.00 |
| SeaTurtleID2022 | -0.1878 | -0.1861 | -0.1464 | +37 | +0.1311 | +0.10 |

Overall: MIEW baseline is worse than 001 on all three validation datasets in this rerun, with the largest degradation on `SeaTurtleID2022`.

## Why Salamander Has Many Clusters

Evidence from artifacts:
- Tuned threshold remains high (`0.90`), identical to 001.
- Validation graph cross-identity edge rate remains very high (`0.9627`).
- With threshold `0.90`, only a small fraction of knn scores survive, so connected components mostly yields singleton/small components.
- Local matching is intentionally disabled (`local.skip_matching: true`), so there is no local evidence to reconnect fragmented identities.

## Artifact Integrity Checks

- Present per dataset: `val_knn_indices.npy`, `val_knn_scores.npy`, `test_knn_indices.npy`, `test_knn_scores.npy`, `clusters.csv`, `diagnostics.json`.
- Present run-level: `summary.json`, `submission.csv`.
- `submission.csv` row count is `2409` (full test union) with `0` rows of `cluster_error_0`.

## Notes

- A0 baseline configuration: raw preprocessing + MIEW + mutual-kNN(50) + connected-components threshold tuning.
- Target datasets run: `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`.
