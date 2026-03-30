# Results: 007-salamander-hybrid-arcface-sam3-probe

**Status**: `valid`
**Date Completed**: 2026-03-20
**Author**: Codex
**Decision Impact**: do not promote the ArcFace-heavy SAL-14 stack or launch `config_full.yaml`; if this branch continues, treat `config_quick_wt_no_arcface.yaml` as the current branch-local control and treat both ArcFace and XGBoost as unproven or currently harmful at the system level

## Summary

This file now reflects the completed SAL-14 control pack, not just the original `quick_wt` rerun. Five completed fold-`0` variants were reviewed: the original quick WT run, `no_arcface`, `no_xgboost`, `wt_disk_lg`-only, and MegaDescriptor-only.

The central conclusion changed materially. The original `quick_wt` story was "competitive but fusion-collapsed onto `wt_disk_lg`." The completed controls show a narrower and more actionable read: ArcFace and XGBoost are not yet justified as net positives in this branch. The best completed run is `config_quick_wt_no_arcface.yaml` at `ari_selected=0.4893`, which beats both the original `quick_wt` run (`0.4351`) and the older grouped-CV Salamander leader from `SAL-02` (`0.4586`) on this scout fold. Disabling XGBoost also improves the original hybrid to `0.4731`. By contrast, the original ArcFace+XGBoost run behaves almost exactly like a disguised `wt_disk_lg` control, and the MegaDescriptor-only control collapses badly.

That does not make SAL-14 ready for promotion. Even the best completed run is still only a single-fold scout, still over-splits heavily, and still trails the stronger square-pad scout references `SAL-29` (`0.5594`) and `SAL-27` (`0.6145`). The right update is therefore: keep the line alive only if the user wants a cheaper no-ArcFace or no-XGBoost follow-up, and do not spend more budget on the heavier full stack yet.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) uses MegaDescriptor plus DBSCAN for Salamander as a starter reference, not the production repo pipeline.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`.
- Previous best-known relevant grouped-CV control: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md), grouped `5`-fold mean `ari_selected=0.4586`.
- Previous square-pad preprocessing anchors: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md) `sam3_masked_rgb_square_pad` fold-`0` `0.2752`; [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md) `tta-vflip` grouped `5`-fold mean `0.2821`.
- Stronger branch-local scout references: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup/results.md) fold-`0` `ari_selected=0.5594`; [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/results.md) fold-`0` `ari_selected=0.6145`.

## Completed Runs

| Config | Job | ARI Selected | Delta vs `quick_wt` | Delta vs A0 baseline | Delta vs `SAL-02` leader | Pairwise F1 | BCubed F1 | Read |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `config_quick_wt_no_arcface.yaml` | `28527` | `0.4893` | `+0.0542` | `+0.3023` | `+0.0307` | `0.4920` | `0.7674` | Best completed SAL-14 variant; removing ArcFace helps |
| `config_quick_wt_no_xgboost.yaml` | `28530` | `0.4731` | `+0.0380` | `+0.2861` | `+0.0145` | `0.4758` | `0.7602` | Better than original hybrid; ArcFace survives when XGBoost is removed |
| `config_quick_wt_wtdisk_only.yaml` | `28529` | `0.4422` | `+0.0071` | `+0.2552` | `-0.0164` | `0.4449` | `0.7468` | Nearly matches original `quick_wt`; confirms DISK dominates that run |
| `config_quick_wt.yaml` | `28526` | `0.4351` | `0.0000` | `+0.2481` | `-0.0235` | `0.4382` | `0.7407` | Original ArcFace+XGBoost WT run; fusion collapses to `wt_disk_lg` |
| `config_quick_megadescriptor_only.yaml` | `28528` | `0.1420` | `-0.2931` | `-0.0450` | `-0.3166` | `0.1443` | `0.6253` | Global-only control fails badly on this fold |

## Key Findings

- ArcFace is not supported as a net system-level gain in the completed pack. The best completed run removes ArcFace entirely and improves ARI from `0.4351` to `0.4893`.
- XGBoost is also not supported as a net gain in this branch. Disabling it improves ARI to `0.4731` and prevents the earlier all-mass-on-DISK fusion collapse.
- The original `quick_wt` result was mostly a DISK control in disguise. Its learned weights were `wt_disk_lg=0.9999981` with effectively zero ArcFace and global contribution, and the explicit `wt_disk_lg`-only control lands at `0.4422`, slightly above it.
- ArcFace is not necessarily useless as a raw signal. In `no_xgboost`, `cosine_arcface` has calibrated `AUC=0.9300` and learned weight `0.2785`, but that is still not enough to beat the simpler `no_arcface` control.
- The MegaDescriptor-only control confirms that the branch's gains come from the local wildlife-tools channels, not from the global backbone alone. It collapses to `0.1420`, below the workspace A0 baseline.
- The best completed run still over-splits badly. `no_arcface` has perfect pairwise precision (`1.0000`) but only `0.3262` recall, predicts `192` clusters for `118` true IDs, and leaves a `0.6979` singleton rate.

## Reproducibility

| Config | Output Dir | Job | State | Elapsed | Max RSS | Host |
|---|---|---:|---|---:|---:|---|
| `config_quick_wt.yaml` | `artifacts/quick_wt` | `28526` | `COMPLETED 0:0` | `03:47:41` | `44.7G` | `node41` |
| `config_quick_wt_no_arcface.yaml` | `artifacts/quick_wt_no_arcface` | `28527` | `COMPLETED 0:0` | `03:33:56` | `43.8G` | `node41` |
| `config_quick_megadescriptor_only.yaml` | `artifacts/quick_megadescriptor_only` | `28528` | `COMPLETED 0:0` | `00:19:00` | `28.6G` | `node81` |
| `config_quick_wt_wtdisk_only.yaml` | `artifacts/quick_wt_wtdisk_only` | `28529` | `COMPLETED 0:0` | `01:02:16` | `35.1G` | `node81` |
| `config_quick_wt_no_xgboost.yaml` | `artifacts/quick_wt_no_xgboost` | `28530` | `COMPLETED 0:0` | `03:20:55` | `41.5G` | `node81` |

Other run history in this folder:

- `28520` (`config_quick_wt.yaml` earlier attempt) failed `OUT_OF_MEMORY`.
- `28517`, `28518`, `28519`, and `28525` were canceled during early smoke/full or pre-rerun setup and are not part of the reviewed evidence set.
- Dataset scope: `SalamanderID2025` only.
- Split strategy / fold: grouped CV, outer fold `0 / 5`.
- Seed: `42`.
- Registry path: `n/a` by standalone experiment design.
- Submission path: `n/a` by standalone experiment design.

## Artifact Validity Checks

- Completed reviewed runs `28526` through `28530` are valid. Each output dir has `summary.json`, `cv_summary.json`, fold-level `summary.json`, `metrics.json`, `_status/final.json`, `_status/review_bundle.json`, and `done.ok`.
- Review readiness is clean for the completed runs. Every completed `_status/review_bundle.json` reports `review_ready=true` with no suspicious signals.
- Historical reviewed runs in this folder do not include the newer shortlist true-pair coverage fields. Future reruns now persist them under `candidate_stats.{fit,val}.true_pair_stats` in the fold outputs and under `shortlist_true_pair_stats` in `summary.json` / `cv_summary.json`; existing artifacts were not backfilled.
- Partial-dataset caveat: `no`. This is a Salamander-only validation experiment, not a mixed-species submission run.
- Submission and registry artifacts are intentionally absent. That is expected for this standalone experiment-local script and not a validity problem.
- The `smoke` and `full` output dirs are incomplete and must not be treated as finished runs. They contain only `started.json` and `progress.json` from canceled jobs, with no `final.json`, no `review_bundle.json`, no `summary.json`, and no `done.ok`.
- Launcher stderr for `28526` ends with repeated scratch-cleanup `OSError: [Errno 16] Device or resource busy` messages on `pymp-*` temp directories. The job still exits `0:0` and writes intact artifacts, so this is log noise rather than model failure.

## Pipeline QA

- The original ArcFace+XGBoost claim is invalidated by the controls. The first reviewed `quick_wt` run looked competitive only because it collapsed onto `wt_disk_lg`; the added ArcFace branch did not survive fusion in that setting.
- The control pack points to an interaction problem, not a single obvious bad component. Removing ArcFace helps the most, but removing XGBoost also helps and restores a non-collapsed mixed-channel weight pattern. The current evidence says the ArcFace+XGBoost combination is the unstable part of the branch.
- Candidate-graph growth alone is not the fix. ArcFace-enabled runs build denser fit graphs (`~0.143` density) than the no-ArcFace runs (`~0.128`), but the extra ArcFace neighbors do not translate into the best final clustering.
- All completed variants still over-split. Even the best run has `45` split true IDs and nearly `70%` singleton clusters, so this is still a scout branch with unresolved recall loss.
- The MegaDescriptor-only control is especially weak under this preprocessing path. It selects a very high threshold (`0.8049`), produces only `31,937` fit candidate pairs, and collapses to `0.0827` pairwise recall on validation.

## Knowledge Update

- Working-knowledge change required: `no`
- Why not: despite `no_arcface` beating the older `0.4586` grouped-CV leader on fold `0`, this remains a single-fold scout, still over-splits materially, and still trails the stronger square-pad branch-local references `0.5594` and `0.6145`

## Artifacts

| Type | Location |
|---|---|
| Reviewed configs | `config_quick_wt.yaml`, `config_quick_wt_no_arcface.yaml`, `config_quick_wt_no_xgboost.yaml`, `config_quick_wt_wtdisk_only.yaml`, `config_quick_megadescriptor_only.yaml` |
| Reviewed outputs | `artifacts/quick_wt`, `artifacts/quick_wt_no_arcface`, `artifacts/quick_wt_no_xgboost`, `artifacts/quick_wt_wtdisk_only`, `artifacts/quick_megadescriptor_only` |
| Fold metrics | `artifacts/*/fold_0/metrics.json` |
| Fold summaries | `artifacts/*/fold_0/summary.json` |
| Aggregate summaries | `artifacts/*/{summary.json,cv_summary.json}` |
| Status bundles | `artifacts/*/_status/` |
| Launcher logs | `artifacts/slurm-28526.{out,err}`, `artifacts/slurm-28527.{out,err}`, `artifacts/slurm-28528.{out,err}`, `artifacts/slurm-28529.{out,err}`, `artifacts/slurm-28530.{out,err}` |

## Next Steps

- Do not launch `config_full.yaml` on the basis of the current evidence.
- If SAL-14 continues, use `config_quick_wt_no_arcface.yaml` as the branch-local control, not the original `quick_wt` stack.
- If the user still wants to salvage ArcFace, test it only against the lighter no-XGBoost route first, because the current evidence points to the ArcFace+XGBoost combination as the unstable interaction.
- If the user wants promotion evidence instead of more fold-`0` triage, the next valid step is grouped-CV or a clearly labeled Kaggle-style holdout probe built from the lighter control, not from the heavier original stack.
