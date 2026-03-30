# Results: 001-salamander-a0-wildlife-calibration-ladder

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: on the raw-A0 `k300_b300` Salamander branch, `wt_aliked_lg` remains the best wildlife-tools single-channel `cal-none` choice, `wt_disk_lg` is the closest challenger, and the next comparison should be a smaller paper-faithful raw-count batch on `ALIKED`, `DISK`, and `SIFT`

## Summary

All five wildlife-tools Phase B `cal-none` runs completed successfully on the raw-A0 `k300_b300` Salamander branch, wrote healthy `_status/` bundles, and are reviewable.

The ARI ranking is:

1. `wt_aliked_lg`: `ari_selected=0.2917`
2. `wt_disk_lg`: `0.2850`
3. `wt_sift_lg`: `0.2752`
4. `wt_loftr`: `0.2690`
5. `wt_superpoint_lg`: `0.2543`

All five channels beat the workspace A0 Salamander baseline `0.1870`, but none beat the stronger reviewed Salamander production stack `SAL-08` `le448-kp1536` at `0.3141`. The main decision from this phase is not a default change. It is a route choice:

- keep `wt_aliked_lg` as the current best raw-A0 wildlife-tools channel
- keep `wt_disk_lg` as the closest serious challenger
- treat `wt_sift_lg` as a useful third comparison arm
- do **not** assume pairbench ranking equals ARI ranking

This phase also cleanly validates the LoFTR backend fix in the single-fold ARI path. `wt_loftr` now runs successfully and produces a real ARI result, but it is not competitive enough to prioritize ahead of `ALIKED`, `DISK`, or `SIFT` for the next branch decision.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) uses MegaDescriptor + DBSCAN for `SalamanderID2025`; there is no host-side single-channel wildlife-tools comparison artifact.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md) reports Salamander `ari_selected=0.1870`.
- Previous best-known relevant stage:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md) established the raw-A0 shortlist branch winner `k300_b300` with `wt_aliked_lg` at `0.2917`.
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen/results.md) ranked pairbench quality as `SIFT > DISK > ALIKED > SuperPoint > LoFTR`.
  - [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) records the stronger reviewed Salamander production stack `SAL-08` `le448-kp1536` at `0.3141`.

## Key Metrics

### Primary Metric

All runs below are:

- `SalamanderID2025` only
- raw A0 preprocessing
- shortlisted with `k=300`, `b_local=300`, `mutual_knn=true`
- one wildlife-tools local channel at a time
- `calibration.method=none`
- `fusion.method=equal_average`
- `clustering.method=components`

| Channel | Job | Status | ARI | Delta vs A0 baseline | Pairwise F1 | BCubed F1 | Val threshold | Notes |
|------|------:|--------|----:|---------------------:|------------:|----------:|--------------:|-------|
| `wt_aliked_lg` | `28332` | completed | `0.2917` | `+0.1047` | `0.3019` | `0.6114` | `0.92` | Best ARI; exact reproduction of the `SAL-16` `k300_b300` bootstrap winner |
| `wt_disk_lg` | `28331` | completed | `0.2850` | `+0.0980` | `0.2963` | `0.6073` | `0.92` | Closest challenger; only `-0.0068` behind `ALIKED` |
| `wt_sift_lg` | `28330` | completed | `0.2752` | `+0.0883` | `0.2883` | `0.5999` | `0.92` | Pairbench leader, but only third on ARI |
| `wt_loftr` | `28333` | completed | `0.2690` | `+0.0820` | `0.2832` | `0.5977` | `0.92` | Backend fix succeeded; meaningful but not front-runner ARI |
| `wt_superpoint_lg` | `28334` | completed | `0.2543` | `+0.0674` | `0.2712` | `0.5861` | `0.90` | Cheapest reviewed baseline among detector channels, but weakest ARI |

### Cluster Profile

| Channel | Predicted clusters | Singleton clusters | Singleton rate | Max cluster size |
|------|--------------------:|-------------------:|---------------:|-----------------:|
| `wt_aliked_lg` | `50` | `41` | `0.8200` | `4` |
| `wt_disk_lg` | `49` | `40` | `0.8163` | `4` |
| `wt_sift_lg` | `47` | `37` | `0.7872` | `4` |
| `wt_loftr` | `47` | `38` | `0.8085` | `4` |
| `wt_superpoint_lg` | `43` | `31` | `0.7209` | `4` |

The stronger channels remain very conservative on this fold: high singleton rates, small maximum cluster size, and no obviously over-merged giant component. That is consistent with the raw-A0 branch behavior.

## Reproducibility

| Field | Value |
|------|-------|
| Experiment root | `experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder` |
| Launch manifest | `experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/launches/ari_wt-run/launch_manifest.json` |
| Generated manifest | `experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/launches/ari_wt-run/generated_configs/manifest.json` |
| Submitted jobs | `28330`, `28331`, `28332`, `28333`, `28334` |
| Submitted-job map | `experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/launches/ari_wt-run/submitted_jobs.tsv` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0/5`, nested tuning inner fold `0/3` |
| Seed | `42` |
| Runner | `python -m animalclef_pipeline run` via `run_single_fold_config.sbatch` |
| Output root | `experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/runs/k300_b300/ari_wt/` |

## Artifact Validity Checks

- Job health: all five jobs are `COMPLETED` in `sacct`.
- Review-bundle health: all five run roots have `_status/review_bundle.json`, `_status/final.json`, `summary.json`, `submission.csv`, and the shared `experiment_registry.jsonl`.
- Review readiness: all five `review_bundle.json` files report `review_ready=true`.
- Suspicious signals: only `partial_submission`, which is expected because this is a Salamander-only run and non-selected benchmark rows are intentionally backfilled.
- Error scan: no pipeline errors were reported in `_status/final.json`; all five final states are `succeeded`.
- Trust level: high for the single-fold channel ranking; medium for promotion into defaults because this phase is still fold-0 discovery rather than grouped 5-fold confirmation.

## Pipeline QA

- The modularized Phase B pack is behaving correctly. `wt_aliked_lg` reproduces the earlier `SAL-16` `k300_b300` result exactly at `0.2917`, which validates the refactor from the umbrella `SAL-17` pack into the dedicated wildlife calibration folder.
- Pairbench ranking did **not** carry over directly to ARI. `wt_sift_lg` was the best pairbench matcher, but `wt_aliked_lg` is the best clustering channel on this fold. That is a useful reminder that pairbench should remain a screening stage, not the final decision rule.
- The LoFTR fallback path is now stable in the main ARI pipeline, not just in pairbench. The completed `28333` run confirms the tensor-backed wildlife-tools contract fix is usable for further comparisons.
- Threshold reporting needs careful reading. The run-level `cluster_params.threshold` is the deployment refit setting, while `val.components_threshold` is the nested-eval comparator tied to the ARI number above. That difference is expected here and not a bug.

## Analysis

### 1. `wt_aliked_lg` is still the best raw-A0 wildlife-tools channel

This phase did not dethrone ALIKED. It simply widened the comparison set and showed that the current best raw-A0 single-channel wildlife-tools result is still `wt_aliked_lg`.

That matters because ALIKED was only the third-best pairbench channel. Once the task becomes clustering ARI rather than pair discrimination, ALIKED comes back to the top.

### 2. `wt_disk_lg` is close enough to matter

`wt_disk_lg` lands only `0.0068` ARI behind ALIKED on the same protocol. That is close enough that it should absolutely survive into the next branch comparison.

If the paper-faithful raw-count branch helps anyone, `DISK` is one of the most plausible places to see it.

### 3. `wt_sift_lg` is a real contender, but not the best current route

`wt_sift_lg` still beats baseline comfortably, so it is not a failed idea. But the important finding is that the pairbench winner is not the ARI winner.

That makes `SIFT` a good third comparison arm for the paper-faithful branch, not the current lead channel.

### 4. `wt_loftr` is fixed, but it should not set the direction

The old blocker is gone. `wt_loftr` now runs and produces real ARI.

But its ARI is weaker than `ALIKED`, `DISK`, and `SIFT`, and its score semantics remain slightly different because detector-style feature-count normalization is not naturally defined for LoFTR. It should stay in the reviewed set, but it should not drive the next route decision.

## Knowledge Update

- Working-knowledge change required: no
- Why not:
  - this is still a single-fold raw-A0 discovery phase
  - it does not beat the reviewed Salamander production winner `SAL-08` `0.3141`
  - the next decision is branch direction, not a new species-wide default

## Artifacts

| Type | Location |
|------|----------|
| Experiment root | [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder) |
| Launch manifest | [launch_manifest.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/launches/ari_wt-run/launch_manifest.json) |
| `wt_aliked_lg` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17-k300_b300-ari_wt-wt-aliked-lg-cal-none/summary.json) |
| `wt_disk_lg` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17-k300_b300-ari_wt-wt-disk-lg-cal-none/summary.json) |
| `wt_sift_lg` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17-k300_b300-ari_wt-wt-sift-lg-cal-none/summary.json) |
| `wt_loftr` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17-k300_b300-ari_wt-wt-loftr-cal-none/summary.json) |
| `wt_superpoint_lg` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17-k300_b300-ari_wt-wt-superpoint-lg-cal-none/summary.json) |

## Next Steps

- Move to the paper-faithful raw-count branch, but keep it smaller than the full five-channel batch.
- Submit only the top three channels from this review:
  - `wt_aliked_lg`
  - `wt_disk_lg`
  - `wt_sift_lg`
- Compare those raw-count `cal-none` runs against the ratio-based results above.
- If raw counts lose on all three, keep the repo on the ratio route and spend the next budget on calibration (`platt`, `isotonic`) for the best ratio channels.
- If raw counts win on one or more channels, continue the paper-faithful route only for those winners.
