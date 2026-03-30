# Results: 002-lynx-miew-cropblack-local-bakeoff

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: `rerun`

## Summary

`LYNX-01` is now fully reviewed. The sweep answered both discovery questions cleanly: plain `crop_black` is a negative on the stronger raw-Miew control, but local verification is a large positive, and the best fold-0 configuration is `crop-black-wt-aliked-lg` at `ari_selected=0.3360`.

The winner beat the reviewed raw Miew anchor (`0.1940`) by `+0.1420` ARI and beat the same-channel raw ALIKED variant (`0.3157`) by `+0.0203`. This is decision-ready as a discovery result, but it is still only fold-0 evidence, so the right immediate action is a narrow confirmation run rather than direct promotion to a durable default.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) uses Miew for Lynx but does not include local matching or this repo's clustering stack; no directly comparable local ARI is reported there.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew/results.md), raw global-only Miew at `ari_selected=0.1940`.
- Previous best-known Lynx preprocessing challenger: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/002-lynx-crop-black-ablation/results.md), MegaDescriptor `crop_black + hflip` at `ari_selected=0.1488`.

## Key Metrics

### Primary Metric

| Scope | ARI | Delta vs main compare target | Notes |
|------|-----|-------------------------------|-------|
| `crop-black-wt-aliked-lg` | `0.3360` | `+0.1420` vs raw Miew control | Discovery winner |
| `crop-black-wt-disk-lg` | `0.3183` | `+0.1242` vs raw Miew control | Runner-up |
| `raw-wt-aliked-lg` | `0.3157` | `+0.1217` vs raw Miew control | Best raw-preprocessing local variant |
| `raw-wt-superpoint-lg` | `0.2750` | `+0.0810` vs raw Miew control | Highest recall, but over-merged |
| `raw-control` | `0.1940` | baseline | Exact reproduction of reviewed raw Miew anchor |
| `crop-black-control` | `0.1661` | `-0.0280` vs raw Miew control | Plain `crop_black` remains a standalone negative |

### Secondary Metrics

| Scope | Pairwise F1 | BCubed F1 | Other | Notes |
|------|-------------|-----------|-------|-------|
| `crop-black-wt-aliked-lg` | `0.3966` | `0.5159` | Pairwise recall `0.2857`; test largest-cluster share `0.2283`; test clusters `98` | Best ARI and best Pairwise F1 in the sweep |
| `crop-black-wt-disk-lg` | `0.3727` | `0.4927` | Pairwise recall `0.2547`; test largest-cluster share `0.2283`; test clusters `102` | Same global graph as winner; local-channel delta only |
| `raw-wt-aliked-lg` | `0.3710` | `0.4930` | Pairwise recall `0.2547`; test largest-cluster share `0.1385`; test clusters `109` | Slightly safer than crop-black ALIKED, but lower recall and ARI |
| `raw-wt-superpoint-lg` | `0.3762` | `0.4971` | Pairwise recall `0.3540`; test largest-cluster share `0.4757`; test clusters `111` | Recall-heavy but much riskier merging |
| `raw-control` | `0.2359` | `0.3961` | Pairwise recall `0.1429`; test largest-cluster share `0.9123`; test clusters `81` | Giant-component prone baseline |
| `crop-black-control` | `0.2073` | `0.3730` | Pairwise recall `0.1242`; test largest-cluster share `0.8890`; test clusters `99` | Denser graph did not rescue standalone Miew |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/config.yaml` |
| Output dir | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/` |
| Registry path | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/experiment_registry.jsonl` |
| Job ID(s) | launcher `28206`; compare bundle `28211`; current variant roots on disk come from successful final jobs `28210`, `28213`, `28215`, `28217`, `28218`, `28219`, `28223`, `28224` |
| Dataset scope | `LynxID2025` only |
| Split strategy / fold | `identity_group_kfold`, fold `0` of `5`, `nested_tuning=true` |
| Seed | `42` |
| Runtime | controls about `2m08s` to `2m34s`; local variants about `3m56s` to `5m05s` wall-clock per run |

## Artifact Validity Checks

- Log health: all 8 reviewed variant roots ended in `_status/final.json` with `state="succeeded"`, wrote `summary.json`, `submission.csv`, `experiment_registry.jsonl`, `_status/review_bundle.json`, and `done.ok`. Successful local-matching runs also emit repeated `multiprocessing.util` tempdir-cleanup tracebacks (`OSError: [Errno 16] Device or resource busy`) during worker teardown; those did not abort the pipeline or suppress outputs, so treat them as non-fatal cleanup noise rather than score corruption.
- Partial-dataset caveat: yes. Every run is Lynx-only, so `submission.csv` backfills missing rows with `cluster_error_0`. That is acceptable for discovery review and not acceptable for final competition submission.
- Submission / summary integrity: good. The comparison bundle, current per-run `summary.json`, and current per-run `clusters.csv` agree on ranking and key metrics.
- Reused outputs or stale artifacts: older failed blocker logs from `28127` / `28128` are still present at the experiment root, and the registry contains duplicate variant entries from reruns. The current variant roots were rewritten by later successful runs, and their metrics match the reviewed comparison bundle.
- Status contract integrity: good. All reviewed variant `_status/review_bundle.json` files report `review_ready=true`.
- Trust level: strong enough for discovery-stage ranking and next-step selection; not strong enough for permanent default promotion without follow-up confirmation.

## Pipeline QA

- Config/registry consistency: good. Generated configs only changed preprocessing mode and single-channel wildlife-tools selection as intended.
- Evaluation protocol issues: this is still fold-0 discovery only. The table ranks configurations on the current nested-tuning protocol, not on grouped CV.
- Implementation concerns: calibration is disabled, so local channels are fused as raw uncalibrated scores after row-wise `rank` normalization, and `equal_average` with `alpha=0.75` makes the local signal dominant on every scored shortlist edge. That is fine for discovery, but it means overly permissive channels can over-merge badly.
- Error summary: no blocking runtime errors in the reviewed successful runs. The old Miew bootstrap failure is resolved by the compatibility shim.

## Analysis

The main result is that local verification, not standalone preprocessing, is the real Lynx lever on this stack. All six local variants beat the raw Miew control by large margins, while `crop-black-control` alone fell from `0.1940` to `0.1661`. That matters because `crop_black` by itself made the global Miew graph slightly denser (`2057 -> 2112` validation shortlist pairs; `13045 -> 13576` test shortlist pairs) but did not improve clustering. So the winning gain is not "crop_black fixed Miew." It is the interaction between `crop_black` and a local verifier.

That interaction is real in this pipeline, not just a hypothesis. [CropBlackBorders](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/preprocess/crop.py) removes outer black borders, crops to the non-black subject region, then square-pads the crop. [run_local_matching](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/stages/local_match_stage.py) passes the same `pre_transform` into the wildlife-tools local channels, and [build_wildlife_tools_channels](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/wildlife_backend.py) then resizes that transformed image to the local long-edge square-padded view before LightGlue matching. With gating off, every shortlist edge is locally rescored, and [combine_global_local](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/fusion/weighted_sum.py) replaces those scored edges with a fusion of `25%` global similarity and `75%` rank-normalized local similarity. So when local matching is enabled, `crop_black` changes both the shortlist itself and the pixel evidence seen by ALIKED, DISK, or SuperPoint.

The best direct comparison is `crop-black-wt-aliked-lg` versus `raw-wt-aliked-lg`, because it isolates the effect of preprocessing for the same local family. The crop-black version improved ARI by `+0.0203`, Pairwise F1 by `+0.0255`, Pairwise recall by `+0.0311`, and BCubed F1 by `+0.0229`. It did this by being slightly less conservative: validation clusters dropped from `21` to `19`, validation singleton rate from `0.5714` to `0.5263`, and test clusters from `109` to `98`. That increased merge risk slightly on test (`largest_cluster_share 0.1385 -> 0.2283`), but the extra recall was worth it on ARI. In other words, the crop-black ALIKED stack recovered same-ID links that raw ALIKED left fragmented.

The best comparison for channel choice is `crop-black-wt-aliked-lg` versus `crop-black-wt-disk-lg`, because those two runs share the same preprocessing, same global graph, same pair counts, and the same tuned validation threshold (`0.92`). The only real difference is the local channel. ALIKED won because it bought more recall than DISK without blowing up merge risk: Pairwise recall `0.2857` versus `0.2547`, BCubed recall `0.3754` versus `0.3488`, with the same test largest-cluster share `0.2283`. Precision is slightly lower for ALIKED on validation (Pairwise precision `0.6479` versus `0.6949`), but not by enough to offset the recall gain. That is why ARI still favors ALIKED.

`raw-wt-superpoint-lg` explains why "highest recall" was not the winning story. It had the best Pairwise recall in the sweep (`0.3540`) and the best BCubed recall (`0.4354`), but it paid for that with much worse Pairwise precision (`0.4014`) and a far larger test giant-component problem (`largest_cluster_share 0.4757`, max test cluster size `450`). Under this ARI-first objective and a components backend, that is classic over-merge behavior: SuperPoint connected many more pairs, but too many of them were the wrong bridges.

This result is also consistent with external priors, though that external context is only supportive, not causal proof. The AnimalCLEF 2025 webmaking paper used a WildFusion stage with multiple local matchers and then applied Lynx-specific background-mask removal plus crop augmentation as a later species refinement, while the official LightGlue project explicitly supports `SuperPoint`, `DISK`, `ALIKED`, and `SIFT`, and the official ALIKED project positions ALIKED as a robust and efficient local descriptor family. That makes the observed pattern plausible: raw Miew already gives a workable shortlist, background suppression alone is too blunt for Lynx, and a cleaner foreground view becomes valuable once a local matcher is actually asked to verify coat-pattern structure on the shortlisted pairs.

Relevant external sources used for interpretation:

- webmaking 2nd place at AnimalCLEF 2025: https://ceur-ws.org/Vol-4038/paper_253.pdf
- LightGlue official repo: https://github.com/cvg/LightGlue
- ALIKED official repo: https://github.com/Shiaoming/ALIKED
- MiewID model card: https://huggingface.co/conservationxlabs/miewid-msv3

## Knowledge Update

- Working-knowledge change required: yes
- If yes: update the Lynx species row and Lynx preprocessing guidance to record that the current best reviewed Lynx setting is now the discovery-only `crop-black-wt-aliked-lg` stack, while plain `crop_black` remains a negative standalone Miew control.

## Artifacts

| Type | Location |
|------|----------|
| Config(s) | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/config.yaml`, `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/generated_configs/*.yaml` |
| Summary | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/comparison_phase_a_variants.{json,md}` and per-variant `summary.json` |
| Status bundle | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/*/_status/` |
| Logs | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/*/run-*.log`, top-level `slurm-*.{out,err}` |
| Registry | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/experiment_registry.jsonl` |
| Other | `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery/launch_manifest.json`, `selected_variants.txt` |

## Next Steps

- Run a narrow confirmation set around `raw-control`, `raw-wt-aliked-lg`, `crop-black-wt-disk-lg`, and `crop-black-wt-aliked-lg`; those are the only variants with a real case for follow-up.
- Keep `raw-wt-superpoint-lg` as a diagnostic high-recall baseline, not a promotion candidate, unless a later calibration or gating change specifically targets its over-merge behavior.
- If the ALIKED winner confirms, treat the next Lynx question as fusion/retrieval refinement on top of Miew plus one strong local channel, not as another plain `crop_black` ablation.
