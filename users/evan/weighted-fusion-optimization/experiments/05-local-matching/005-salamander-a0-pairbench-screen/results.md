# Results: 005-salamander-a0-pairbench-screen

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: the wildlife-tools pairbench screen is now complete; prioritize `wt_sift_lg` and `wt_disk_lg` for the next raw-A0 ARI review, keep `wt_aliked_lg` as a broader third candidate, and treat `wt_loftr` as fixed but low-priority rather than blocked.

## Summary

The LoFTR backend fix worked.

The rerun `28329` completed cleanly in the dedicated `005` phase folder, wrote `pair_benchmark_summary.json`, `pair_benchmark_metrics.json`, and `_status/done.ok`, and logged the expected fallback that tensor-backed detector-free LoFTR cannot use `match_ratio`, so the pipeline falls back to raw match counts instead of crashing.

That unblocks the pairbench stage, but it does not make LoFTR a front-runner. On the shared Salamander raw-A0 `k300_b300` benchmark, `wt_loftr` reaches `PR AUC=0.6421` and `ROC AUC=0.5798`, which is only a small gain over the `global` reference (`0.6205` / `0.5659`) and worse than all four other reviewed local channels. Its one clear advantage is speed: at `0.0143s` per pair, it is the fastest matcher in this screen.

Supporting QA note: the same fallback path also completed in the main single-fold ARI path (`28333`, `wt_loftr cal-none`) with a clean `summary.json` and `ari_selected=0.2690`, so the fix appears to work beyond pairbench. That ARI result belongs to the calibration ladder review, not this pairbench stage.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) does not define a pair-benchmark stage, so there is no host-level pairbench reference. The closest host anchor is MegaDescriptor + DBSCAN for `SalamanderID2025`.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md) records the raw A0 Salamander ARI baseline at `0.1870`; this pairbench does not measure ARI directly.
- Previous best-known for this stage: none. This remains the first dedicated Salamander raw-A0 wildlife-tools pairbench screen in the staged pipeline.

## Key Metrics

### Primary Pairbench Metrics

All runs below use the same Salamander candidate-pair benchmark:

- `349` images
- `124` identities
- `702` total pairs
- `352` positive pairs
- `350` negative pairs
- shortlist retrieval `k=300`, `b_local=300`, `mutual_knn=true`
- pair sampling `positives_per_id=8`, `hard_negative_ratio=0.5`, `seed=42`

| Channel | Job | Status | PR AUC | Delta vs `global` | ROC AUC | Delta vs `global` | Runtime / Pair | Notes |
|------|------:|--------|------:|------------------:|-------:|------------------:|---------------:|-------|
| `global` | n/a | reference | `0.6205` | `0.0000` | `0.5659` | `0.0000` | n/a | Same global signal recorded inside each run |
| `wt_sift_lg` | `28322` | completed | `0.7746` | `+0.1541` | `0.7107` | `+0.1447` | `0.0332s` | Best matcher quality |
| `wt_disk_lg` | `28323` | completed | `0.7127` | `+0.0922` | `0.6239` | `+0.0579` | `0.0244s` | Best quality/runtime tradeoff |
| `wt_aliked_lg` | `28324` | completed | `0.6971` | `+0.0766` | `0.6242` | `+0.0583` | `0.0225s` | Slightly weaker than `wt_disk_lg`, slightly faster |
| `wt_superpoint_lg` | `28326` | completed | `0.6861` | `+0.0656` | `0.6114` | `+0.0454` | `0.0210s` | Strong low-cost baseline, but not a quality leader |
| `wt_loftr` | `28329` | completed | `0.6421` | `+0.0216` | `0.5798` | `+0.0139` | `0.0143s` | Fastest matcher, weakest local quality |

### Ranking

By PR AUC, the local-channel ranking is:

1. `wt_sift_lg`
2. `wt_disk_lg`
3. `wt_aliked_lg`
4. `wt_superpoint_lg`
5. `wt_loftr`

By runtime per pair, the ranking is:

1. `wt_loftr`
2. `wt_superpoint_lg`
3. `wt_aliked_lg`
4. `wt_disk_lg`
5. `wt_sift_lg`

That means the practical frontier is:

- best quality: `wt_sift_lg`
- best balanced candidate: `wt_disk_lg`
- broad third candidate: `wt_aliked_lg`
- cheapest reviewed fallback: `wt_loftr`, but with only marginal quality gain over `global`

## Reproducibility

| Field | Value |
|------|-------|
| Primary launch manifest | `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/launches/pairbench-pairbench/launch_manifest.json` |
| LoFTR rerun manifest | `experiments/05-local-matching/005-salamander-a0-pairbench-screen/artifacts/launches/pairbench-pairbench/launch_manifest.json` |
| Submitted-job maps | `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/launches/pairbench-pairbench/submitted_jobs.tsv`; `experiments/05-local-matching/005-salamander-a0-pairbench-screen/artifacts/launches/pairbench-pairbench/submitted_jobs.tsv` |
| Config roots | original four channels under `004/.../generated_configs/k300_b300/pairbench/`; LoFTR rerun under `005/.../generated_configs/k300_b300/pairbench/` |
| Output roots | original four channels under `004/.../artifacts/runs/k300_b300/pairbench/`; LoFTR rerun under `005/.../artifacts/runs/k300_b300/pairbench/` |
| Job ID(s) | launchers `28321`, `28327`; child jobs `28322`, `28323`, `28324`, `28326`, `28329` |
| Superseded failed run | `28325` is the pre-fix LoFTR failure and should not be used as the current result |
| Dataset scope | `SalamanderID2025` only |
| Branch | raw A0 + selected shortlist branch `k300_b300` |
| Runner | `python -m animalclef_pipeline pair-bench` via `run_pair_bench_config.sbatch` |
| Seed | `42` |

## Artifact Validity Checks

- Job health:
  - `28322`, `28323`, `28324`, `28326`, and `28329` are `COMPLETED` in `sacct`.
  - `28325` is the stale pre-fix LoFTR failure and is superseded by `28329`.
- Completed-run artifact integrity: good. All five reviewed results now have `pair_benchmark_summary.json` or `pair_benchmark_metrics.json` plus `_status/final.json` and `_status/done.ok`.
- Stale-artifact caveat: yes, but contained. The old failed LoFTR tree under `004/.../wt-loftr/` still exists and should be treated as historical failure evidence only. The reviewed rerun wrote into the dedicated `005` tree, so there is no ambiguity in the current result path.
- Monitoring caveat: the generic `_status/review_bundle.json` files are still false negatives for pairbench. They expect `summary.json` and `submission.csv`, so healthy pairbench runs continue to report `missing_summary` / `missing_submission`.
- Partial-dataset caveat: none beyond the intended Salamander-only scope. This stage is benchmark-only and does not produce submission files.
- Trust level: high for ranking all five local channels on the shared pair benchmark, but still not sufficient by itself to claim clustering gains.

## Pipeline QA

- Config/registry consistency: acceptable across the mixed provenance. The `004` launch manifest covers the original four channels, the `005` launch manifest covers the LoFTR rerun, and each run directory's `_status/final.json` agrees with its config path and job ID.
- LoFTR score-mode contract: the executed configs still request `local.match_score_mode=match_ratio`, but tensor-backed detector-free LoFTR does not expose per-image feature counts. The new behavior is correct for the current wildlife-tools contract: log the limitation and fall back to raw match counts instead of crashing.
- End-to-end sanity check: the same fallback message appears in the completed ARI run `28333` under [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/results.md). That does not change this pairbench ranking, but it does increase confidence that the fix is not pairbench-only.
- Review-contract mismatch: pairbench still uses `pair_benchmark_summary.json`, but the current automated review bundle only understands the single-run `summary.json` / `submission.csv` contract.
- Error summary: no blocker remains in the reviewed LoFTR rerun. The only open issue is the generic pairbench review-bundle mismatch.

## Analysis

### 1. The LoFTR fix worked

The central review question was whether the backend patch actually unblocked LoFTR. The answer is yes. Job `28329` completed, wrote the expected pairbench artifacts, and logged the intended fallback instead of throwing `AttributeError: 'Tensor' object has no attribute 'get'`.

That is enough to close the old implementation blocker in this experiment.

### 2. `wt_loftr` is fast, but it is not a strong matcher on this benchmark

`wt_loftr` is not a failed idea anymore, but it is not a strong result either. Its gains over `global` are modest:

- `+0.0216` PR AUC
- `+0.0139` ROC AUC

That is well behind every other reviewed local channel. Its one clear positive is runtime: `0.0143s` per pair is the best in the screen.

### 3. The pairbench ordering did not change at the top

The rerun leaves the main decision intact:

- `wt_sift_lg` remains the best quality result.
- `wt_disk_lg` remains the cleanest quality/runtime compromise.
- `wt_aliked_lg` remains a reasonable third candidate if broader coverage is useful.

LoFTR's successful rerun does not displace any of those channels in the review order.

### 4. Pairbench is now complete, but ARI should decide promotion

This phase has done its job: it ranked the single-channel wildlife-tools candidates before broader clustering work. The next real decision should come from the raw-A0 single-fold ARI stage once the rest of the `cal-none` wildlife runs finish.

The already-finished LoFTR ARI run (`28333`) is directionally consistent with the pairbench story: it works and improves on the raw A0 global baseline, but it is not obviously strong enough from pairbench evidence alone to jump the queue ahead of `wt_sift_lg` or `wt_disk_lg`.

## Knowledge Update

- Working-knowledge change required: no
- Why not: this is still a pair-discrimination screen, not a reviewed ARI-backed clustering result. It changes experiment ordering, not the current best-known Salamander stack.

## Artifacts

| Type | Location |
|------|----------|
| Dedicated phase folder | [005-salamander-a0-pairbench-screen](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen) |
| Original screen manifest | [launch_manifest.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/launches/pairbench-pairbench/launch_manifest.json) |
| LoFTR rerun manifest | [launch_manifest.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen/artifacts/launches/pairbench-pairbench/launch_manifest.json) |
| `wt_sift_lg` metrics | [pair_benchmark_metrics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/runs/k300_b300/pairbench/004-sal17-k300_b300-pairbench-wt-sift-lg/SalamanderID2025/pair_benchmark_metrics.json) |
| `wt_disk_lg` metrics | [pair_benchmark_metrics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/runs/k300_b300/pairbench/004-sal17-k300_b300-pairbench-wt-disk-lg/SalamanderID2025/pair_benchmark_metrics.json) |
| `wt_aliked_lg` metrics | [pair_benchmark_metrics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/runs/k300_b300/pairbench/004-sal17-k300_b300-pairbench-wt-aliked-lg/SalamanderID2025/pair_benchmark_metrics.json) |
| `wt_superpoint_lg` metrics | [pair_benchmark_metrics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/runs/k300_b300/pairbench/004-sal17-k300_b300-pairbench-wt-superpoint-lg/SalamanderID2025/pair_benchmark_metrics.json) |
| `wt_loftr` rerun metrics | [pair_benchmark_metrics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen/artifacts/runs/k300_b300/pairbench/004-sal17-k300_b300-pairbench-wt-loftr/SalamanderID2025/pair_benchmark_metrics.json) |
| `wt_loftr` rerun status | [final.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen/artifacts/runs/k300_b300/pairbench/004-sal17-k300_b300-pairbench-wt-loftr/_status/final.json) |
| `wt_loftr` stale failed run | [final.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/runs/k300_b300/pairbench/004-sal17-k300_b300-pairbench-wt-loftr/_status/final.json) |
| `wt_loftr` ARI follow-up | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/artifacts/runs/k300_b300/ari_wt/004-sal17-k300_b300-ari_wt-wt-loftr-cal-none/summary.json) |

## Next Steps

- Let the remaining wildlife `cal-none` jobs finish, then review [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/results.md) as the ARI-first decision stage.
- If you want the narrow next batch only, keep `wt_sift_lg` and `wt_disk_lg` as the priority channels.
- If you want a broader but still disciplined batch, keep `wt_aliked_lg` as the third candidate and treat `wt_loftr` as a resolved low-cost fallback rather than a priority challenger.
