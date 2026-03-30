# Results: 005-salamander-a0-kornia-tuning-ladder

**Status**: `pending`
**Last Updated**: 2026-03-18
**Author**: Codex
**Decision Impact**: reviewed `disk_lg_budget` for the launched `r384` subset only; `kp1536-r384` is the smallest viable `kornia_disk_lg` anchor, `kp1024-r384` regresses, and nothing here displaces `kornia_disk_smnn + platt` as the strongest Kornia fold-0 control

## Summary

This review covers the three `disk_lg_budget` runs that were actually launched from the phase manifest, not the full `3 x 3` budget matrix described in the pack README. The selected subset was `local_resize_long_edge=384` with `kornia_max_kp in {1024,1536,2048}`.

Within that reviewed subset, `kp1536-r384` and `kp2048-r384` tie at `ari_selected=0.3734`, matching the earlier `002` `kornia_disk_lg + platt` rerun, while `kp1024-r384` drops to `0.3486`. Lowering the keypoint cap alone did not produce a meaningful wall-time win on the same H100 queue class, so this phase does not justify grouped-CV promotion for `disk_lg` yet. If the LightGlue branch stays alive, `kp1536-r384` is the only reasonable anchor for the next narrow follow-up.

## Reviewed Scope

- Reviewed phase: `disk_lg_budget`
- Reviewed subset only:
  - `005-sal24-disk-lg-budget-kp1024-r384-cal-platt`
  - `005-sal24-disk-lg-budget-kp1536-r384-cal-platt`
  - `005-sal24-disk-lg-budget-kp2048-r384-cal-platt`
- Not launched from the phase definition:
  - all `r320` variants
  - all `r352` variants
- Remaining planned phases:
  - `disk_lg_pair_volume`
  - `disk_smnn_budget`

## Compare Against

- Competition host baseline:
  - `examples/animalclef-2026-baseline.py`
- Workspace baseline:
  - `experiments/01-baseline/001-baseline-megadescriptor`
  - Salamander `ari_selected=0.1870`
- Previous best-known Kornia fold-0 control:
  - `experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder`
  - `kornia_disk_smnn + platt`
  - `ari_selected=0.4173`
- Previous best-known `kornia_disk_lg` fold-0 control:
  - `experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder`
  - `kornia_disk_lg + platt`
  - `ari_selected=0.3734`
- Current best-known Salamander grouped-CV route:
  - `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision`
  - grouped 5-fold mean `ari_selected=0.4586`

## Key Metrics

### Primary Metric

| Variant | ARI | Delta vs best Kornia control (`0.4173`) | Delta vs prior `disk_lg + platt` (`0.3734`) | Notes |
|------|-----:|--------------------------------------------:|---------------------------------------------:|-------|
| `kp1024-r384` | `0.3486` | `-0.0687` | `-0.0248` | clear regression from larger caps |
| `kp1536-r384` | `0.3734` | `-0.0439` | `+0.0000` | smallest cap that preserved the known `disk_lg` result |
| `kp2048-r384` | `0.3734` | `-0.0439` | `+0.0000` | no ARI gain over `1536` |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | Threshold | Pred Clusters | Singleton Rate | Job | Elapsed | MaxRSS |
|------|-------------:|----------:|----------:|--------------:|---------------:|-----|---------|-------:|
| `kp1024-r384` | `0.3604` | `0.6271` | `0.70` | `46` | `0.7391` | `28438` | `00:21:53` | `3002080K` |
| `kp1536-r384` | `0.3860` | `0.6384` | `0.70` | `44` | `0.7045` | `28439` | `00:22:08` | `3475672K` |
| `kp2048-r384` | `0.3860` | `0.6384` | `0.70` | `44` | `0.7045` | `28440` | `00:21:29` | `3597856K` |

## Reproducibility

| Field | Value |
|------|-------|
| Experiment path | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder` |
| Reviewed launch subset | `artifacts/launches/disk_lg_budget-run/launch_manifest.json` selected `3` `r384` variants |
| Generated config root | `artifacts/launches/disk_lg_budget-run/generated_configs/` |
| Output root | `artifacts/runs/disk_lg_budget/` |
| Registry path | `artifacts/runs/disk_lg_budget/experiment_registry.jsonl` |
| Job IDs | `28438`, `28439`, `28440` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | grouped outer fold `0/5`, nested inner fold `0/3` |
| Nested tuning sizes | `fit=145`, `eval=62`, validation pool `281`, capped validation rows `207` |
| Seed | `42` |
| Hardware from `sacct` | `1x H100`, `8` CPU, `32G` RAM per job |

## Artifact Validity Checks

- Log health:
  - all three run roots contain `_status/final.json`, `_status/review_bundle.json`, `_status/done.ok`, `summary.json`, `submission.csv`, and the shared `experiment_registry.jsonl`
  - no `_status/done.fail` files were present
  - expected SLURM stdout/stderr files were not found under the runner script's declared log path, so log review had to rely on `_status/` plus `sacct`
- Partial-dataset caveat:
  - yes
  - each `submission.csv` has `2410` lines and `1720` backfilled `cluster_error_0` rows
  - acceptable for Salamander-only discovery, not acceptable for final benchmark submissions
- Submission / summary integrity:
  - all three runs wrote both `summary.json` and `submission.csv`
  - registry rows match the summary metrics and output directories
- Reused outputs or stale artifacts:
  - no evidence of stale or reused outputs
  - final status timestamps align with the `sacct` completion records
- Status contract integrity:
  - `3/3` reviewed runs have `started.json`, `progress.json`, `heartbeat.json`, `final.json`, `review_bundle.json`, and `done.ok`
  - `review_bundle.json` only flagged the expected `partial_submission` signal
- Trust level:
  - high for the launched `r384` subset
  - moderate for the full `disk_lg_budget` phase because the `r320` and `r352` branches were not run

## Pipeline QA

- Config/registry consistency:
  - `launch_manifest.json`, `submitted_jobs.tsv`, `_status/final.json`, and `experiment_registry.jsonl` all agree on the executed config paths and output roots
- Evaluation protocol issues:
  - none beyond the intended fold-0-only discovery scope
  - nested tuning was applied as intended on all three runs
- Implementation concerns:
  - the experiment pack description says `disk_lg_budget` is a `3 x 3` sweep, but the reviewed launch explicitly requested only the three `r384` configs
  - results here should therefore be treated as a reviewed sub-screen, not as the complete phase answer
  - `kp1536-r384` and `kp2048-r384` produce identical clustering metrics and identical `clusters.csv`
  - current evidence says the `disk_lg` branch saturates by `kornia_max_kp=1536` on this fold
  - lowering `kornia_max_kp` alone did not materially reduce wall time, which supports the existing runtime review that Kornia cost is dominated elsewhere
  - the missing SLURM stdout/stderr files are an artifact gap that should be fixed before later run reviews
- Error summary:
  - none in pipeline execution
  - all reviewed jobs completed with `ExitCode 0:0`

## Analysis

The strongest conclusion from the launched subset is narrow but usable: `kornia_disk_lg` does not need `kornia_max_kp=2048` to recover its current fold-0 ceiling on the raw `k300_b300` route. `kp1536-r384` matches `kp2048-r384` exactly on ARI, Pairwise F1, BCubed F1, threshold, cluster count, singleton rate, and final cluster assignments. That makes `1536` the smallest reviewed cap that preserves the current `disk_lg` operating point.

The weaker conclusion is also important: `kp1024-r384` is not a safe budget cut on this branch. It drops ARI by `0.0248`, Pairwise F1 by `0.0256`, and BCubed F1 by `0.0113`, while also increasing singleton-heavy fragmentation. If the goal is ARI-first Kornia screening, `1024` should be treated as a reviewed negative on this exact `r384` setup.

This screen does not rescue `disk_lg` as the main Kornia candidate. The best reviewed outputs here only tie the earlier `002` `kornia_disk_lg + platt` rerun at `0.3734`; they do not beat it. More importantly, they still trail the stronger Kornia control `kornia_disk_smnn + platt` at `0.4173`, and they remain well below the current grouped-CV Salamander leader at `0.4586`.

Runtime evidence also cuts against spending more blind budget on the keypoint cap alone. On the same H100 queue class, all three jobs finished in roughly `21.5` to `22.1` minutes. The lower caps reduced memory somewhat, but not wall time in a meaningful way. That means `kornia_max_kp` is not currently a strong standalone runtime lever for this LightGlue branch, at least on the reviewed `r384` setting.

## Knowledge Update

- Working-knowledge change required: no
- Why:
  - this is still fold-0 discovery evidence
  - the reviewed subset does not beat the best current Kornia or overall Salamander anchors
  - the pack README explicitly says only grouped 5-fold winners should update shared working knowledge

## Artifacts

| Type | Location |
|------|----------|
| Proposal | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/proposal.md` |
| Launch manifest | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/launches/disk_lg_budget-run/launch_manifest.json` |
| Selected variants | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/launches/disk_lg_budget-run/selected_variants.tsv` |
| Submitted jobs | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/launches/disk_lg_budget-run/submitted_jobs.tsv` |
| Output root | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/runs/disk_lg_budget/` |
| Registry | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/runs/disk_lg_budget/experiment_registry.jsonl` |
| Reviewed run roots | `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/runs/disk_lg_budget/005-sal24-disk-lg-budget-kp1024-r384-cal-platt/`, `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/runs/disk_lg_budget/005-sal24-disk-lg-budget-kp1536-r384-cal-platt/`, `experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/runs/disk_lg_budget/005-sal24-disk-lg-budget-kp2048-r384-cal-platt/` |
| Runner script | `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_single_fold_config.sbatch` |

## Next Steps

1. If `kornia_disk_lg` stays alive, anchor any `disk_lg_pair_volume` follow-up on `kp1536-r384`, not `kp1024-r384` or `kp2048-r384`.
2. Do not spend grouped-CV budget on `disk_lg` yet; `kornia_disk_smnn + platt` remains the stronger Kornia fold-0 candidate.
3. If the original phase question still needs the resize dimension answered, continue with a narrow `r352` or `r320` challenger around the `kp1536` anchor rather than resurrecting the full `3 x 3` matrix.
4. If Kornia budget is scarce, prioritize `disk_smnn_budget` over more `disk_lg` cap-only sweeps.
5. Fix or document the missing SLURM log persistence path before the next Kornia artifact review so future QA can include direct stdout/stderr inspection.
