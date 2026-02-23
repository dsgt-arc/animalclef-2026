# Results: 001-descriptor-matcher-ari

**Date Reviewed**: 2026-02-22 17:32 EST  
**Author**: evan  
**Status**: complete (7/7 runs complete)

## Completion and Health Audit

| Array Task | Run Key | Job / Log | Status | Completion Timestamp |
|------------|---------|-----------|--------|----------------------|
| 0 | global-only | `run-26566.log` | complete | 2026-02-22 15:07:38 |
| 1 | wt-superpoint | `run-26567.log` | complete | 2026-02-22 15:23:56 |
| 2 | wt-aliked | `run-26568.log` | complete | 2026-02-22 15:21:52 |
| 3 | wt-disk | `run-26569.log` | complete | 2026-02-22 15:22:06 |
| 4 | kornia-keynet | `run-26570.log` | complete | 2026-02-22 15:23:31 |
| 5 | kornia-disk | `run-26571.log` | complete | 2026-02-22 15:15:48 |
| 6 | mixed-all | `run-26564.log` | complete | 2026-02-22 16:50:26 |

Log audit:

- No `Traceback` or fatal runtime failure signatures were found in any completed run logs.
- `TexasHornedLizards` consistently skipped calibration and validation due `n_train=0` (expected by design), then clustered test with global-only fallback.
- Kornia warnings were present and non-fatal:
  - `kornia_disk_adalam`: failed extraction on `1/679` images
  - `kornia_keynet_adalam`: failed extraction on `3/679` and `1/449` images
  - `LAF contains no keypoints` warnings from Kornia internals (empty-feature fallback path)

## Artifact Integrity Checks

- All `summary.json` and `diagnostics.json` files parse successfully with `jq`.
- For all 7 run keys, all 4 dataset folders contain both `clusters.csv` and `diagnostics.json`.
- For every dataset/run pair, `clusters.csv` row count equals `diagnostics.n_test`.
- `submission.csv` exists for each run key.

## Validation ARI (All Completed Runs)

| Run Key | Lynx ARI | Salamander ARI | SeaTurtle ARI | Mean ARI (3 labeled datasets) |
|---------|----------|----------------|---------------|-------------------------------|
| global-only | 0.1200 | 0.1083 | 0.7261 | 0.3182 |
| wt-superpoint | 0.1877 | 0.2080 | 0.7282 | 0.3746 |
| wt-aliked | 0.2232 | 0.1866 | 0.7282 | 0.3793 |
| wt-disk | 0.2229 | 0.2090 | 0.7282 | 0.3867 |
| kornia-keynet | 0.1270 | 0.1130 | 0.7261 | 0.3221 |
| kornia-disk | 0.1256 | 0.1539 | 0.7378 | 0.3391 |
| mixed-all | **0.2541** | **0.3375** | **0.7476** | **0.4464** |

Best run by labeled dataset:

- `LynxID2025`: `mixed-all` (`0.2541`)
- `SalamanderID2025`: `mixed-all` (`0.3375`)
- `SeaTurtleID2022`: `mixed-all` (`0.7476`)

`mixed-all` learned weights (validation):

- `LynxID2025`: `wt_disk_lg=0.7037`, `wt_aliked_lg=0.1448`, `wt_superpoint_lg=0.0849`, Kornia channels low (`~0.03` each)
- `SalamanderID2025`: `wt_superpoint_lg=0.4630`, `wt_disk_lg=0.4228`, `wt_aliked_lg=0.0808`, Kornia channels low (`<=0.0234`)
- `SeaTurtleID2022`: balanced mix across all five channels (`0.03` to `0.31`)

## Cluster Fragmentation Snapshot

### SalamanderID2025 (test clustering shape + validation quality)

| Run Key | #Clusters | #Singletons | Singleton Ratio | Largest Cluster | Pairwise F1 (val) | Pairwise Recall (val) | B-cubed F1 (val) | alpha | agglo_thr |
|---------|-----------|-------------|-----------------|-----------------|-------------------|-----------------------|------------------|-------|-----------|
| global-only | 489 | 425 | 0.617 | 59 | n/a | n/a | n/a | 0.5000 | 0.200 |
| wt-superpoint | 510 | 431 | 0.626 | 39 | 0.2109 | 0.1971 | 0.6101 | 0.7286 | 0.100 |
| wt-aliked | 484 | 392 | 0.569 | 39 | 0.1896 | 0.1828 | 0.5962 | 0.9500 | 0.100 |
| wt-disk | 495 | 403 | 0.585 | 39 | 0.2119 | 0.2003 | 0.6120 | 0.9500 | 0.100 |
| kornia-keynet | 535 | 463 | 0.672 | 50 | 0.1167 | 0.1240 | 0.5779 | 0.0500 | 0.150 |
| kornia-disk | 521 | 420 | 0.610 | 30 | 0.1566 | 0.1320 | 0.5834 | 0.0500 | 0.100 |
| mixed-all | 551 | 487 | 0.707 | 16 | **0.3387** | **0.2178** | **0.6565** | 0.7064 | 0.225 |

### SeaTurtleID2022 (test clustering shape)

| Run Key | #Clusters | #Singletons | Largest Cluster |
|---------|-----------|-------------|-----------------|
| global-only | 269 | 147 | 8 |
| wt-superpoint | 253 | 124 | 8 |
| wt-aliked | 244 | 114 | 7 |
| wt-disk | 258 | 132 | 8 |
| kornia-keynet | 267 | 146 | 9 |
| kornia-disk | 281 | 165 | 7 |
| mixed-all | 280 | 160 | 6 |

## Why So Many Salamander Clusters?

What the finished artifacts show:

- Salamander test (`n_test=689`) remains highly fragmented in every run: `484` to `551` clusters.
- Singleton-heavy behavior is consistent across channels: `392` to `487` singletons (`56.9%` to `70.7%` of test images).
- This is not a job-failure artifact; all runs completed and wrote valid outputs.
- The pattern tracks low validation pairwise recall (`0.1240` to `0.2178`) despite better ARI in stronger runs, which means merges are still conservative.

Interpretation:

- The current regime (mutual KNN graph + top-`b=50` local scoring + connectivity-constrained agglomerative clustering) favors precision over recall on Salamander.
- `mixed-all` improves validation ARI substantially but further increases test fragmentation (`551` clusters, largest cluster size only `16`), suggesting better local purity but limited long-range merges.

## Source Code Sanity Check (`src/animalclef_pipeline`)

No direct correctness bug was found that would explain crashes or missing outputs. Two implementation risks stood out:

1. `optimize_weights_powell` tunes ARI without graph connectivity, but final validation/test clustering uses connectivity.
   - In `src/animalclef_pipeline/fusion.py` (`tune_agglo_threshold(...)` inside optimization), connectivity is not passed.
   - In `src/animalclef_pipeline/main.py`, threshold selection and final clustering pass `connectivity=val_connectivity` / `test_connectivity`.
   - This objective mismatch can bias learned weights/alpha toward a denser graph assumption than actual clustering.
2. `local.use_ransac_collector` appears unused.
   - `src/animalclef_pipeline/config.py` defines it.
   - `src/animalclef_pipeline/local_wildlife_tools.py` currently always instantiates `CollectCounts` and does not branch on this flag.

## Wildlife-Tools / Kornia Docs Cross-Check

External references reviewed during this audit:

- wildlife-tools docs: `SimilarityPipeline`, `MatchLightGlue`, `CollectCounts`, and the WildFusion tutorial flow  
  https://wildlifedatasets.github.io/wildlife-tools/getting_started/similarity/  
  https://wildlifedatasets.github.io/wildlife-tools/api/similarity/
- Kornia API/docs: `match_adalam`, `KeyNetAffNetHardNet`, `DISK` behavior (including keypoint-return edge cases and padding options)  
  https://kornia.readthedocs.io/en/latest/feature.html  
  https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.DISK
- Kornia source warning path for empty keypoints (`LAF contains no keypoints`)  
  https://kornia.readthedocs.io/en/v0.7.0/_modules/kornia/feature/integrated.html

The current pipeline usage is broadly aligned with these APIs, and the observed Kornia warnings are consistent with documented empty-keypoint edge cases rather than a hard failure.

## Reproducibility Notes

- Master SLURM array job: `26564` (`--array=0-6`)
- Per-run logs are in `experiments/all/001-descriptor-matcher-ari/artifacts/<run-key>/run-<jobid>.log`
- Core output contracts present for all runs:
  - `summary.json`
  - per-dataset `diagnostics.json` and `clusters.csv`
  - `submission.csv`
