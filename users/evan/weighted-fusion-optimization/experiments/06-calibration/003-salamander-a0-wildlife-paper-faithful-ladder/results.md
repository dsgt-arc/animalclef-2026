# Results: 003-salamander-a0-wildlife-paper-faithful-ladder

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: the paper-faithful raw-count `cal-none` route loses decisively; keep the Salamander wildlife-tools branch on `match_ratio` and do not promote uncalibrated raw counts without a separate calibration-rescue experiment

## Summary

This branch failed cleanly and decisively.

All three paper-faithful `cal-none` runs completed successfully, wrote healthy `_status/` bundles, and produced identical degenerate clustering behavior:

- `wt_aliked_lg`: `ari_selected=0.0000`
- `wt_disk_lg`: `ari_selected=0.0000`
- `wt_sift_lg`: `ari_selected=0.0000`

The failure mode is consistent across channels:

- tuned `components_threshold=0.05`
- `pred_n_clusters=1`
- `pred_n_singleton_clusters=0`
- `pred_cluster_size_max=62`

So the route decision is clear. On this Salamander raw-A0 `k300_b300` protocol, uncalibrated raw match counts plus no local-score normalization collapse the validation split into one cluster and lose badly to the ratio-based route.

This does **not** prove that every paper-faithful raw-count idea is useless. It proves that the specific uncalibrated `cal-none` route is not a viable default in this repo. If raw counts are ever revisited, it should only be as a calibration-rescue question, not as the next default direction.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) does not provide a comparable wildlife-tools single-channel raw-count branch.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md) reports Salamander `ari_selected=0.1870`.
- Direct comparison control: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/results.md) reviewed the ratio-based `cal-none` results on the same raw-A0 `k300_b300` branch:
  - `wt_aliked_lg`: `0.2917`
  - `wt_disk_lg`: `0.2850`
  - `wt_sift_lg`: `0.2752`

## Key Metrics

### Primary Metric

All runs below are:

- `SalamanderID2025` only
- raw A0 preprocessing
- `k=300`, `b_local=300`, `mutual_knn=true`
- one wildlife-tools local channel at a time
- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- `calibration.method=none`
- `fusion.method=equal_average`
- `clustering.method=components`

| Channel | Job | Status | Raw-count ARI | Ratio ARI control | Delta raw minus ratio | Pairwise F1 | BCubed F1 | Val threshold | Cluster outcome |
|------|------:|--------|--------------:|------------------:|----------------------:|------------:|----------:|--------------:|----------------|
| `wt_aliked_lg` | `28337` | completed | `0.0000` | `0.2917` | `-0.2917` | `0.0909` | `0.1185` | `0.05` | single cluster |
| `wt_disk_lg` | `28340` | completed | `0.0000` | `0.2850` | `-0.2850` | `0.0909` | `0.1185` | `0.05` | single cluster |
| `wt_sift_lg` | `28341` | completed | `0.0000` | `0.2752` | `-0.2752` | `0.0909` | `0.1185` | `0.05` | single cluster |

### Cluster Profile

All three runs produced the same validation cluster profile:

| Metric | Value |
|------|------:|
| Predicted clusters | `1` |
| Singleton clusters | `0` |
| Singleton rate | `0.0000` |
| Max cluster size | `62` |

That is the validation-eval size, so the whole eval split was merged into one component.

## Reproducibility

| Field | Value |
|------|-------|
| Experiment root | `experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder` |
| Launchers | `28336`, `28338`, `28339` |
| Child jobs | `28337`, `28340`, `28341` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0/5`, nested tuning inner fold `0/3` |
| Seed | `42` |
| Runner | `python -m animalclef_pipeline run` via `run_single_fold_config.sbatch` |
| Output root | `experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/artifacts/runs/k300_b300/ari_wt/` |

## Artifact Validity Checks

- Job health: all three jobs are `COMPLETED` in `sacct`.
- Review-bundle health: all three runs have `_status/review_bundle.json`, `_status/final.json`, `summary.json`, `submission.csv`, and the shared `experiment_registry.jsonl`.
- Review readiness: all three `review_bundle.json` files report `review_ready=true`.
- Suspicious signals: only `partial_submission`, which is expected for Salamander-only debug runs.
- Error scan: all three `_status/final.json` files report `state=succeeded` and `Pipeline completed successfully.`
- Trust level: high for the conclusion that uncalibrated raw counts are a bad route on this protocol, because the failure is large, consistent, and channel-independent.

## Pipeline QA

- This is not a crash or a missing-artifact problem. The runs completed normally and produced valid summaries.
- The three runs are effectively identical despite different local channels. That strongly suggests the failure comes from the score route itself, not from a specific descriptor.
- The degenerate threshold floor `0.05` plus one-cluster outcome is exactly the kind of scale-collapse risk that the earlier repo ratio-based branch was avoiding.
- The public-paper prior did not survive direct translation into this uncalibrated ARI-first setup. That is a legitimate result, not an implementation mismatch.

## Analysis

### 1. `match_ratio` wins decisively

The direct route question is now answered.

For the three most relevant wildlife-tools channels on raw A0:

- `ALIKED`: ratio wins
- `DISK`: ratio wins
- `SIFT`: ratio wins

And it is not a close call. Raw counts lost by `0.2752` to `0.2917` ARI depending on the channel, with all raw-count runs collapsing to `0.0`.

### 2. The failure is route-level, not channel-level

If only one channel had collapsed, the route decision would still be open. But all three channels collapsed in the same way:

- same threshold
- same cluster profile
- same metrics

That makes the conclusion much stronger. The problem is the uncalibrated raw-count route, not the choice of local feature family.

### 3. The public-paper hypothesis is still narrower than "use raw counts"

The public winner notes and wildlife-tools docs justified this test, but they did not guarantee it would work in the repo's current ARI-first single-channel setup.

The right interpretation is:

- the public papers justified trying raw counts
- this repo just showed that raw counts without calibration are not a viable Salamander default

### 4. If raw counts are revisited, it should only be as a rescue test

The only remaining reason to spend more compute on this branch would be a narrow rescue test such as:

- `wt_aliked_lg` raw-count + `platt`
- or `wt_aliked_lg` raw-count + `isotonic`

But route direction should **not** move toward raw counts until such a rescue test proves otherwise.

## Knowledge Update

- Working-knowledge change required: no
- Why not:
  - this is still fold-0 route-selection evidence, not a grouped 5-fold default change
  - the main durable workspace default remains the stronger reviewed Salamander `SAL-08` stack

## Artifacts

| Type | Location |
|------|----------|
| Experiment root | [003-salamander-a0-wildlife-paper-faithful-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder) |
| `wt_aliked_lg` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17faithful-k300_b300-ari_wt-wt-aliked-lg-cal-none/summary.json) |
| `wt_disk_lg` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17faithful-k300_b300-ari_wt-wt-disk-lg-cal-none/summary.json) |
| `wt_sift_lg` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17faithful-k300_b300-ari_wt-wt-sift-lg-cal-none/summary.json) |
| Ratio control review | [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/results.md) |

## Next Steps

- Stay on the ratio-based route.
- Do **not** submit more raw-count `cal-none` runs.
- Next high-value jobs should be ratio-based calibration on the strongest channels:
  - `wt_aliked_lg` + `platt`
  - `wt_aliked_lg` + `isotonic`
  - `wt_disk_lg` + `platt`
  - `wt_disk_lg` + `isotonic`
- If you still want to test whether calibration can rescue raw counts, do only one narrow rescue run first, preferably `wt_aliked_lg` raw-count + `isotonic`.
