# Results: 001-baseline-megadescriptor-a0

**Date Completed**: 2026-03-01 (UTC, registry timestamp `2026-03-01T16:29:25.741744+00:00`)  
**Author**: evan

## Summary

Global-only MegaDescriptor baseline with connected-components clustering (`k=50`, `b=50`, mutual-kNN, no local matching, no calibration), rerun with `TexasHornedLizards` included.

Main outcomes:
- Strong on `SeaTurtleID2022` validation (`ari_selected=0.7389`).
- `SalamanderID2025` remains highly fragmented on test (611 clusters for 689 images; 95.58% singleton clusters).
- `TexasHornedLizards` is test-only (no train/val IDs locally) and collapses into a giant test component (2 clusters total; largest cluster share 99.64%).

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
| LynxID2025 | 47 | 0.0589 | 0.2538 | 0.1826 | 0.4161 | 0.4952 | 13 | 0.6923 | 0.70 | 0.8931 |
| SalamanderID2025 | 62 | 0.1870 | 0.1961 | 0.8333 | 0.1111 | 0.5608 | 52 | 0.8462 | 0.90 | 0.9671 |
| SeaTurtleID2022 | 223 | 0.7389 | 0.7447 | 0.9955 | 0.5949 | 0.7824 | 78 | 0.5385 | 0.75 | 0.8397 |

Cross-dataset aggregates (datasets with validation only):
- Macro: `ari_selected=0.3283`, `pairwise_f1=0.3982`, `bcubed_f1=0.6128`
- n_val-weighted: `ari_selected=0.5350`, `pairwise_f1=0.5649`, `bcubed_f1=0.6988`

## Test Artifact Cluster Profile (`clusters.csv`)

| Dataset | n_test | n_clusters_test | n_singletons_test | singleton_rate_test | max_cluster_size_test | largest_cluster_share_test |
|---|---:|---:|---:|---:|---:|---:|
| LynxID2025 | 946 | 32 | 28 | 0.8750 | 912 | 0.9641 |
| SalamanderID2025 | 689 | 611 | 584 | 0.9558 | 33 | 0.0479 |
| SeaTurtleID2022 | 500 | 266 | 172 | 0.6466 | 13 | 0.0260 |
| TexasHornedLizards | 274 | 2 | 1 | 0.5000 | 273 | 0.9964 |

Interpretation:
- `SalamanderID2025`: over-fragmented (very high singleton rate).
- `LynxID2025`: opposite failure mode with a dominant giant component.
- `SeaTurtleID2022`: moderate fragmentation, closest to plausible cluster structure among in-scope labeled datasets.
- `TexasHornedLizards`: near-complete collapse into one giant component with this global-only setup.

## Why Salamander Has Many Clusters

Evidence from artifacts:
- Tuned threshold is high (`0.90`) for Salamander in both baselines.
- Validation graph cross-identity edge rate is very high (`0.9671`), indicating weak identity separation in global-only graph edges.
- With threshold `0.90`, only a small fraction of knn scores survive, so connected components mostly returns singleton/small components.
- Local matching is intentionally disabled (`local.skip_matching: true`), so there is no local evidence to reconnect true mates.

## Artifact Integrity Checks

- Present per dataset: `val_knn_indices.npy`, `val_knn_scores.npy`, `test_knn_indices.npy`, `test_knn_scores.npy`, `clusters.csv`, `diagnostics.json`.
- Present run-level: `summary.json`, `submission.csv`.
- `submission.csv` row count is `2409` (full test union) with `0` rows of `cluster_error_0`.

## Notes

- A0 baseline configuration: raw preprocessing + MegaDescriptor + mutual-kNN(50) + connected-components threshold tuning.
- Target datasets run: `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`.
