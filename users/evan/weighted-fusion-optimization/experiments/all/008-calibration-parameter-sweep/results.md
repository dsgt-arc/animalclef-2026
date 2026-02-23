# Results: 008-calibration-parameter-sweep

**Date Reviewed**: 2026-02-23  
**Author**: evan

## Summary

This sweep is **partially complete**.  
6/13 runs finished end-to-end (`summary.json` + `submission.csv`), 2 additional runs reached validation metrics before cancellation, and 5 runs were canceled before usable validation metrics.

Observed best profiles so far:
- `LynxID2025`: `hardneg` (completed winner)
- `SalamanderID2025`: `hardneg` among completed runs; `light` is currently best by validation ARI but did not finish test stage
- `SeaTurtleID2022`: no completed run yet; only `baseline` has a logged validation ARI
- `TexasHornedLizards`: control run did not start pipeline before cancellation

**Verdict**: inconclusive (partial sweep; reruns required).

## Completion Audit

- No Python traceback/runtime exception found in run logs.
- Unfinished jobs were externally canceled by SLURM around `2026-02-23 10:40` (`slurmstepd ... CANCELLED` in `artifacts/slurm-26635_*.err`).
- Completed runs produced full expected outputs (`diagnostics.json`, `clusters.csv`, `summary.json`, `submission.csv`).

| Run Key | Job ID | Status | Last Confirmed Stage |
|---|---:|---|---|
| lynx-baseline | 26652 | completed | submission written |
| lynx-light | 26653 | completed | submission written |
| lynx-hardneg | 26659 | completed | submission written |
| lynx-posrich | 26660 | completed | submission written |
| salamander-baseline | 26661 | completed | submission written |
| salamander-light | 26663 | canceled | test stage, `wt_disk_lg` started |
| salamander-hardneg | 26666 | completed | submission written |
| salamander-posrich | 26667 | canceled | validation fusion optimization in progress |
| seaturtle-baseline | 26671 | canceled | test stage, `kornia_keynet_adalam` started |
| seaturtle-light | 26672 | canceled | validation fusion optimization in progress |
| seaturtle-hardneg | 26673 | canceled | validation fusion optimization in progress |
| seaturtle-posrich | 26679 | canceled | env/setup completed; pipeline not started |
| texas-control | 26635 | canceled | env/setup completed; pipeline not started |

## Completed Run Metrics

| Run Key | Dataset | Profile | ARI | Pairwise F1 | B-cubed F1 | n_calib | n_val | agglo_thr | alpha |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| lynx-baseline | LynxID2025 | baseline | 0.3713 | 0.3772 | 0.5080 | 272 | 401 | 0.400 | 0.7341 |
| lynx-light | LynxID2025 | light | 0.3734 | 0.3785 | 0.5077 | 272 | 401 | 0.375 | 0.7501 |
| lynx-hardneg | LynxID2025 | hardneg | **0.3760** | **0.3811** | **0.5112** | 272 | 401 | 0.375 | 0.7473 |
| lynx-posrich | LynxID2025 | posrich | 0.3713 | 0.3772 | 0.5080 | 272 | 401 | 0.400 | 0.7341 |
| salamander-baseline | SalamanderID2025 | baseline | 0.4009 | 0.4020 | 0.6795 | 315 | 568 | 0.250 | 0.7346 |
| salamander-hardneg | SalamanderID2025 | hardneg | **0.4086** | **0.4097** | **0.6835** | 315 | 568 | 0.250 | 0.7324 |

Delta vs baseline for completed comparisons:
- Lynx `hardneg`: +0.0047 ARI, +0.0039 Pairwise F1.
- Salamander `hardneg`: +0.0077 ARI, +0.0077 Pairwise F1.

## Partial Metrics From Unfinished Runs

| Run Key | Dataset | Profile | Best Logged Validation ARI | Notes |
|---|---|---|---:|---|
| salamander-light | SalamanderID2025 | light | **0.4110** | Best Salamander ARI seen so far, but run canceled during test local matching. |
| salamander-posrich | SalamanderID2025 | posrich | n/a | Canceled during Powell optimization before metric log line. |
| seaturtle-baseline | SeaTurtleID2022 | baseline | **0.7452** | Reached test stage; canceled at `kornia_keynet_adalam` test channel. |
| seaturtle-light | SeaTurtleID2022 | light | n/a | Canceled during Powell optimization before metric log line. |
| seaturtle-hardneg | SeaTurtleID2022 | hardneg | n/a | Canceled during Powell optimization before metric log line. |
| seaturtle-posrich | SeaTurtleID2022 | posrich | n/a | Canceled before pipeline startup. |
| texas-control | TexasHornedLizards | control | n/a | Canceled before pipeline startup. |

## Salamander Fragmentation Analysis

Completed Salamander runs are heavily over-fragmented on test:

| Run Key | n_test | n_clusters | singleton_images | singleton_image_ratio | max_cluster_size |
|---|---:|---:|---:|---:|---:|
| salamander-baseline | 689 | 570 | 499 | 0.724 | 7 |
| salamander-hardneg | 689 | 567 | 498 | 0.723 | 7 |

Interpretation:
- Fragmentation is real and substantial (about 72% singleton images).
- Validation metrics show very high precision but low recall for Salamander (`pairwise_precision` about 0.86 to 0.88 vs `pairwise_recall` about 0.26 to 0.27), consistent with conservative merges.
- This is aligned with selected threshold (`agglo_threshold=0.25`) and mutual-KNN connectivity-constrained clustering.

## Source-Code Sanity Check (Targeted)

No obvious correctness bug was found in `src/` from this review. Key observations:

1. `hard_negative_ratio` changes composition, not total negative count.
   `src/animalclef_pipeline/calibration.py:53` to `src/animalclef_pipeline/calibration.py:55` sets total negatives to `len(pos_pairs)` regardless of ratio.
2. Lynx `baseline` and `posrich` can collapse to near-identical sampled positives under current per-ID caps.
   `src/animalclef_pipeline/calibration.py:39` to `src/animalclef_pipeline/calibration.py:43` caps positive pairs per identity at available combinations; with `calib_max_per_id=4`, max combinations per identity are limited.
3. Clustering is intentionally connectivity-constrained when `mutual_knn=true`.
   `src/animalclef_pipeline/retrieval.py:42` to `src/animalclef_pipeline/retrieval.py:52` and `src/animalclef_pipeline/cluster_agglo.py:35` to `src/animalclef_pipeline/cluster_agglo.py:41`.
4. Threshold tuning tie-break favors higher recall and then fewer clusters only within a small ARI tie margin.
   `src/animalclef_pipeline/cluster_agglo.py:50` to `src/animalclef_pipeline/cluster_agglo.py:71`.
5. Kornia extraction failures are handled defensively (empty descriptors + continue), not fatal unless all samples fail.
   `src/animalclef_pipeline/local_kornia.py:147` to `src/animalclef_pipeline/local_kornia.py:155`.

## Rerun Queue (Priority)

1. `salamander-light` (best logged Salamander validation ARI; canceled late in test stage).
2. `seaturtle-baseline` (has usable validation ARI; canceled late in test stage).
3. `salamander-posrich`, `seaturtle-light`, `seaturtle-hardneg` (all canceled during optimization).
4. `seaturtle-posrich`, `texas-control` (did not start pipeline; rerun from scratch).

Recommended array resubmission for missing tasks:

```bash
sbatch --array=5,7,8,9,10,11,12 experiments/all/008-calibration-parameter-sweep/train.sbatch
```

## External Reference Checks

These run behaviors are consistent with current docs/examples:
- Wildlife-tools WildFusion docs: shortlist budget `B` and `priority_pipeline` behavior, and calibration workflow examples: https://wildlifedatasets.github.io/wildlife-tools/sim_wildfusion/
- Wildlife-tools overview (examples included in package docs): https://wildlifedatasets.github.io/wildlife-tools/
- Kornia feature recommendations (LoFTR/DISK guidance): https://kornia.readthedocs.io/en/latest/feature.html
- Kornia module behavior for empty keypoints warning path (matches observed logs): https://kornia.readthedocs.io/en/v0.7.0/_modules/kornia/feature/integrated.html

## Artifacts

| Type | Location |
|---|---|
| SLURM logs | `experiments/all/008-calibration-parameter-sweep/artifacts/slurm-26635_*.{out,err}` |
| Run logs | `experiments/all/008-calibration-parameter-sweep/artifacts/*/run-*.log` |
| Completed summaries | `experiments/all/008-calibration-parameter-sweep/artifacts/*/summary.json` |
| Dataset diagnostics | `experiments/all/008-calibration-parameter-sweep/artifacts/*/*/diagnostics.json` |
