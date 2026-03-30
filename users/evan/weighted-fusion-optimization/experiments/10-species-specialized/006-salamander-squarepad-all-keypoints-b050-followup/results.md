# Results: 006-salamander-squarepad-all-keypoints-b050-followup

**Status**: `valid`
**Date Completed**: 2026-03-19
**Author**: Codex
**Decision Impact**: keep only `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300` as the next square-pad follow-up candidate; the cheaper `b=50` scout is useful for branch-local triage, but it does not replace `SAL-27` as the branch ceiling estimate

## Summary

All three fold-`0` fast-scout variants completed cleanly and gave a clear ranking. The full stack `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300` won at Salamander `ari_selected=0.5594`, ahead of both `no-spotconst` and `no-geometry`, which tied at `0.5404`.

This is a positive result for cheap scouting, but not a full replacement for the parent protocol. The fast scout preserved a healthy dense retrieval graph and cut deployed local pairs by about `88%` relative to the `SAL-27` winner, but it also dropped about `0.0550` ARI versus that parent (`0.6145 -> 0.5594`). The geometry ablations also answer the main caveat from `SAL-27`: removing `spot_constellation` or all geometry did not improve the branch, but the earlier "geometry dominates everything" story did not survive either.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) uses MegaDescriptor + DBSCAN for Salamanders and does not cover this weighted square-pad local stack.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`.
- Previous best-known for target species/stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md), grouped `5`-fold mean `ari_selected=0.4586`.
- Immediate parent branch: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/results.md), fold-`0` `ari_selected=0.6145`.

## Key Metrics

### Primary Metric

| Variant | Fold-0 ARI Selected | Delta vs workspace A0 | Delta vs grouped-CV leader | Delta vs `SAL-27` parent | Notes |
|------|---------------------:|----------------------:|---------------------------:|-------------------------:|-------|
| `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300` | `0.5594` | `+0.3724` | `+0.1008` | `-0.0550` | Best run; only promoted follow-up candidate |
| `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300-no-spotconst` | `0.5404` | `+0.3534` | `+0.0818` | `-0.0741` | Removing `spot_constellation` hurt slightly |
| `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300-no-geometry` | `0.5404` | `+0.3534` | `+0.0818` | `-0.0741` | Full geometry removal also hurt slightly |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | Alpha | Agglo Threshold | Test Local Pairs | Runtime |
|------|-------------:|----------:|------:|----------------:|-----------------:|--------:|
| `full stack` | `0.5714` | `0.7534` | `0.6741` | `0.45` | `10214` | `04:34:55` |
| `no-spotconst` | `0.5538` | `0.7440` | `0.7628` | `0.45` | `10214` | `04:07:46` |
| `no-geometry` | `0.5538` | `0.7440` | `0.7822` | `0.40` | `10214` | `03:45:57` |

### Weight Pattern

| Variant | Largest learned weights | Interpretation |
|------|--------------------------|----------------|
| `full stack` | `wt_disk_lg=0.1779`, `kornia_disk_adalam=0.1499`, `wt_superpoint_lg=0.1369`, `wt_aliked_lg=0.1313` | Best run uses a flatter local mix; `spot_constellation=0.0526` is now minor rather than dominant |
| `no-spotconst` | `spot_delaunay=0.3597`, `wt_disk_lg=0.1647`, `kornia_keynet_adalam=0.1477` | Removing `spot_constellation` pushes weight heavily onto `spot_delaunay`, but does not improve ARI |
| `no-geometry` | `wt_disk_lg=0.2571`, `kornia_disk_smnn=0.1804`, `kornia_keynet_adalam=0.1490`, `kornia_keynet_smnn=0.1641` | Geometry-free fallback is viable, but still trails the full stack |

## Reproducibility

| Field | Value |
|------|-------|
| Experiment path | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup` |
| Configs | `configs/rd1024-k300-b050-threxp-cal300.yaml`, `configs/rd1024-k300-b050-threxp-cal300-no-spot-constellation.yaml`, `configs/rd1024-k300-b050-threxp-cal300-no-geometry.yaml` |
| Output root | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/artifacts/fold_0` |
| Registry path | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/artifacts/fold_0/experiment_registry.jsonl` |
| Job ID(s) | launcher `28495`; child runs `28496`, `28497`, `28498` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0 / 5`, nested tuning enabled with inner fold `0 / 3` |
| Seed | `42` |
| Runtime | `28496`: `03:45:57`; `28497`: `04:07:46`; `28498`: `04:34:55` |

## Artifact Validity Checks

- Log health: launcher logs `slurm-launch-28495.{out,err}` and shared runner logs `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/slurm-ac26-sal17-run-28496.*`, `28497.*`, and `28498.*` show no `Traceback`, `ERROR`, or failed-run markers. `sacct` reports `ExitCode 0:0` for launcher and all three child jobs.
- Partial-dataset caveat: yes. Each run is Salamander-only and `_status/final.json` marks `partial_submission=true`, which is expected for a species-only scout and not acceptable for final submission use.
- Submission / summary integrity: every variant wrote `summary.json`, `submission.csv`, `SalamanderID2025/diagnostics.json`, `SalamanderID2025/clusters.csv`, `_status/final.json`, `_status/review_bundle.json`, and `done.ok`. Each review bundle reports `review_ready=true`.
- Reused outputs or stale artifacts: the checked-in launch manifest, `submitted_jobs.tsv`, registry, and per-run `_status/final.json` files all agree on the reviewed run set `28496-28498`. No stale child-run mix was found.
- Status contract integrity: intact for all three runs. The only reported suspicious signal is the expected `partial_submission` flag.
- Trust level: high for choosing one next square-pad candidate; insufficient for changing Salamander defaults or working knowledge by itself.

## Pipeline QA

- Config/registry consistency: the configs, per-run `_status/final.json`, registry entries, and summaries agree on `k=300`, `b=50`, `calib_max_total=300`, `calibration.method=platt`, `fusion.optimizer=random_dirichlet`, `sam3_masked_rgb_square_pad`, and `clustering.method=agglo`.
- Threshold-search interpretation: unlike `SAL-27`, this pack no longer shows universal boundary pressure. The expanded grid runs selected `0.45`, `0.45`, and `0.40`, and no variant moved above the old ceiling value. That weakens the earlier "we mainly needed a higher agglo threshold" story, even though the winning full-stack run still peaks at `0.45`.
- Geometry interpretation: the full stack still wins by `+0.0191` ARI over both ablations, so removing geometry is not justified by this scout. But the earlier `spot_constellation` dominance does not reproduce: in the winning run it falls to `0.0526`, and the no-spot/no-geometry variants tie. The stable reading is "geometry gives a small net lift here," not "one geometry channel is the main driver."
- Efficiency / graph health: the dense retrieval graph remains healthy in all three variants (`86356` test KNN pairs, `0` isolated nodes), so this is not the `SAL-28` failure mode. The cost cut comes from pruning local evaluation only: the `SAL-27` winning parent deployed `86338` test local pairs, while `SAL-29` deploys `10214`.
- Error summary: none beyond the expected partial-submission flag.

## Analysis

This experiment succeeds at the narrow question it asked. The fast `b=50` scout is strong enough to keep this square-pad weighted branch alive: all three variants stay far above the workspace A0 baseline, and the full stack even beats the current grouped-CV Salamander leader on this single fold. That makes the pack decision-useful.

It does not, however, erase the parent-budget gap. The best `SAL-29` run is still `0.0550` ARI behind the `SAL-27` winner, while using the same dense `k=300` retrieval graph. The obvious trade is that `SAL-29` buys speed and cheaper local matching, not a free improvement. Compared with the `SAL-27` winner, the full `SAL-29` run cuts runtime from `06:07:56` to `04:34:55` and shrinks deployed test local pairs from `86338` to `10214`, but that efficiency comes with measurable clustering loss.

The geometry story also got cleaner. The full stack remains best, so the follow-up should not drop geometry. But the win is modest, and the old `spot_constellation`-heavy interpretation is now stale. The best run's weight mass is spread across regular wildlife-tools and Kornia channels, with `spot_constellation` reduced to a small supporting role.

The threshold question is partly resolved too. The expanded grid did not reveal a better operating point above `0.45`, and one ablation chose `0.40`. That means the old "all variants are clipped by the threshold ceiling" caveat is no longer the main blocker on this cheaper scout pack.

The right operational reading is narrow: `SAL-29` is a credible fast branch-local scout, but not the final word on branch strength. If this line continues, carry only the full-stack `SAL-29` winner into grouped CV and keep `SAL-27` as the high-budget reference point rather than relaunching the old optimizer pack.

## Knowledge Update

- Working-knowledge change required: no
- Why not: this remains a fold-`0` scout. It is strong enough to choose one grouped-CV follow-up, but not strong enough to replace the reviewed grouped-CV Salamander defaults in `docs/concepts/working-knowledge.md`.

## Artifacts

| Type | Location |
|------|----------|
| Proposal | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/proposal.md` |
| Config directory | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/configs/` |
| Launcher | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/submit_b050_followup.sbatch` |
| Launch manifest | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/artifacts/launches/default/launch_manifest.json` |
| Submitted jobs | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/artifacts/launches/default/submitted_jobs.tsv` |
| Fold-0 outputs | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/artifacts/fold_0/` |
| Status bundles | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/artifacts/fold_0/*/_status/` |
| Shared runner logs | `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/slurm-ac26-sal17-run-28496.*`, `28497.*`, `28498.*` |
| Registry | `experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/artifacts/fold_0/experiment_registry.jsonl` |
| External research note | `docs/references/deep-research/2026-03-19-sal29-b050-followup-priors.md` |

## Next Steps

1. If this square-pad branch continues, take only `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300` into grouped CV and keep the expanded agglo threshold grid.
2. Do not relaunch `no-spotconst` or `no-geometry` unless the user explicitly wants control reruns; both lost `0.0191` ARI and did not simplify the story enough to justify immediate extra budget.
3. Keep `SAL-27` as the high-budget ceiling reference for this branch, but use `SAL-29` as the cheaper scout pack if more fold-`0` square-pad triage is needed.
