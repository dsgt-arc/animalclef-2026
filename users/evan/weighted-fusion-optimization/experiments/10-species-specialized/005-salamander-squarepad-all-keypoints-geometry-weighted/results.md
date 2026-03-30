# Results: 005-salamander-squarepad-all-keypoints-geometry-weighted

**Status**: `valid`
**Date Completed**: 2026-03-19
**Author**: Codex
**Decision Impact**: keep only `agglo-random-dirichlet-1024-sparse` as the follow-up candidate, but expand the agglomerative threshold grid before grouped-CV confirmation because all three reviewed variants hit the current `0.45` ceiling

## Summary

All three fold-0 weighted runs completed cleanly and answer the intended question positively. On the square-pad all-keypoint-plus-geometry Salamander stack, weighted fusion avoids the earlier broad-channel collapse: `agglo-random-dirichlet-1024-sparse` leads at `ari_selected=0.6145`, ahead of `agglo-powell-control` `0.6044` and `agglo-random-dirichlet-default` `0.5945`.

This is strong enough to justify one follow-up run, but not to change defaults yet. The evidence is still single-fold, the branch uses a user-requested `local_resize_long_edge=512`, and the main comparison anchors in working knowledge are grouped-CV runs. There is also a new tuning caveat: all three reviewed agglo variants selected the maximum searched threshold `0.45`, so the clustering search range is visibly truncated. The right decision is still narrow: keep only the `1024-sparse` random-Dirichlet variant as the candidate to continue, treat the other two runs as supporting evidence that learned weighting makes this broad square-pad stack viable, and resolve the threshold ceiling before spending grouped-CV budget.

The learned weights are the main technical signal here. `spot_constellation` is the largest-weight channel in all three variants, reaching `0.3372` in the winning sparse search, while `wt_disk_lg` is the main non-geometry companion and `kornia_keynet_smnn` is almost zeroed out in the best run (`0.0023`). Combined with the high fitted `alpha` values (`0.834-0.950`), this says the fold-0 gain is coming from a heavily local-driven weighted fusion, not from a disguised global-only fallback.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for Salamanders and does not include this repo's square-pad multichannel local stack.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`.
- Best reviewed square-pad preprocessing control: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation` `sam3_masked_rgb_square_pad` fold-0 `ari_selected=0.2752`.
- Best reviewed square-pad local anchor: `experiments/05-local-matching/001-salamander-aliked-operating-point` grouped 5-fold mean `ari_selected=0.3141`.
- Negative broad-channel reference: `experiments/07-fusion/003-salamander-a0-all-matchers-platt` grouped 5-fold mean `ari_selected=0.3490` under naive all-channel `equal_average`.
- Prior geometry-negative reference: `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry` `raw-plus-both-geometry` fold-0 `ari_selected=0.2331` under uncalibrated `equal_average`.
- Current overall reviewed Salamander leader: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` raw core-4 `matches + platt + powell_linear`, grouped 5-fold mean `ari_selected=0.4586`.

## Key Metrics

### Primary Metric

| Variant | Fold-0 ARI Selected | Delta vs workspace A0 | Delta vs square-pad global control | Delta vs sweep winner | Notes |
|------|---------------------:|----------------------:|-----------------------------------:|----------------------:|-------|
| `agglo-random-dirichlet-1024-sparse` | `0.6145` | `+0.4275` | `+0.3393` | `0.0000` | Best run; highest Pairwise F1 and BCubed F1 |
| `agglo-powell-control` | `0.6044` | `+0.4174` | `+0.3292` | `-0.0101` | Strong simple-control runner-up |
| `agglo-random-dirichlet-default` | `0.5945` | `+0.4075` | `+0.3193` | `-0.0199` | Weakest of the three; still clearly positive vs the main fold-0 anchors |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | Alpha | Val Clusters | Val Singleton Rate | Test Clusters |
|------|-------------:|----------:|------:|-------------:|-------------------:|--------------:|
| `agglo-random-dirichlet-1024-sparse` | `0.6260` | `0.7739` | `0.9132` | `35` | `0.4857` | `504` |
| `agglo-powell-control` | `0.6165` | `0.7674` | `0.9500` | `34` | `0.4706` | `480` |
| `agglo-random-dirichlet-default` | `0.6074` | `0.7640` | `0.8343` | `34` | `0.5000` | `471` |

### Weight Pattern

| Variant | Largest learned weights | Interpretation |
|------|--------------------------|----------------|
| `agglo-random-dirichlet-1024-sparse` | `spot_constellation=0.3372`, `wt_disk_lg=0.1378`, `wt_superpoint_lg=0.0910` | Best run is also the sparsest; it concentrates on one geometry channel plus a narrow local-support set |
| `agglo-powell-control` | `spot_constellation=0.1485`, `kornia_keynet_adalam=0.1029`, `wt_superpoint_lg=0.0976`, `wt_disk_lg=0.0975` | Powell keeps the stack much flatter and finishes second |
| `agglo-random-dirichlet-default` | `spot_constellation=0.2887`, `wt_disk_lg=0.2014`, `wt_superpoint_lg=0.0907` | Similar shape to the sparse winner, but less selective on weaker channels |

## Reproducibility

| Field | Value |
|------|-------|
| Experiment path | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted` |
| Configs | `configs/agglo-powell-control.yaml`, `configs/agglo-random-dirichlet-default.yaml`, `configs/agglo-random-dirichlet-1024-sparse.yaml` |
| Output root | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/fold_0` |
| Registry path | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/fold_0/experiment_registry.jsonl` |
| Job IDs | `28460`, `28461`, `28462` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0 / 5`, nested tuning enabled with inner fold `0 / 3` |
| Seed | `42` |
| Runtime | `28460`: `22158s`; `28461`: `22064s`; `28462`: `25117s` |

## Artifact Validity Checks

- Log health: the child runner logs `slurm-ac26-sal17-run-28460.{out,err}`, `28461.{out,err}`, and `28462.{out,err}` show no `Traceback`, `ERROR`, or failed-run markers.
- Partial-dataset caveat: yes. Each `submission.csv` is Salamander-only and intentionally backfills `1720` missing benchmark rows with `cluster_error_0`. That is acceptable for species-focused review and not acceptable for final submission use.
- Submission / summary integrity: all three variants wrote `summary.json`, `SalamanderID2025/diagnostics.json`, `SalamanderID2025/clusters.csv`, `_status/final.json`, `_status/review_bundle.json`, and `done.ok`. Each `submission.csv` has `2410` lines including header; each `clusters.csv` has `690` lines including header.
- Reused outputs or stale artifacts: the current launch manifest and `submitted_jobs.tsv` agree on the reviewed run set `28460-28462`. Older root-level launcher logs `slurm-launch-28451.*` and `slurm-launch-28455.*` belong to earlier retargeted submissions and should not be used as provenance for the final fold-0 review.
- Status contract integrity: intact for all three runs; each review bundle marks the run `review_ready=true`.
- Trust level: high for choosing one grouped-CV candidate from this fold-0 scout; insufficient for changing current best-known defaults.

## Pipeline QA

- Config/registry consistency: the checked-in configs, per-run `_status/final.json`, and fold-0 registry entries all agree on `k=300`, `b=300`, `sam3_masked_rgb_square_pad`, `tta_vflip=true`, `match_score_mode=matches`, `calibration.method=platt`, and `clustering.method=agglo`.
- Evaluation protocol issues: this is still fold `0` only. Comparisons to the grouped-CV Salamander leader at `0.4586` are directional and decision-useful for follow-up selection, but not strong enough for immediate default replacement.
- Threshold-search ceiling: the checked-in agglo grid in `configs/agglo-random-dirichlet-1024-sparse.yaml` ends at `0.45`, and every reviewed variant (`powell`, `random-dirichlet-default`, `random-dirichlet-1024-sparse`) selected `agglo_threshold=0.45` in `diagnostics.json`. Because `tune_agglo_threshold()` in [`agglo.py`](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/cluster/agglo.py) does not automatically prefer the last grid value, this is real boundary pressure rather than a tie-break artifact. The current fold-0 winner is therefore valid only with the caveat that its best agglo threshold is unresolved above `0.45`.
- Geometry-weight interpretation caveat: the winning run assigns `spot_constellation=0.3372`, but a direct post-hoc probe on the saved calibration and validation splits shows that `spot_constellation` is not a strong standalone channel here. On the exact sampled calibration pairs used for Platt fitting, raw positives and negatives are nearly indistinguishable (`0.9814` vs `0.9843`, ROC AUC `0.5026`), and the saved Platt model for `calib_spot_constellation.pkl` has a negative slope (`coef=-0.2370`). On the validation subset, `spot_constellation` alone gives effectively zero clustering signal under the checked-in agglo grid. The most plausible reading is that the optimizer is using this channel as a score-shaping regularizer that pulls the fused local matrix toward an almost constant `~0.50`, not as evidence that spot geometry is genuinely strong on this split.
- Channel-health check: all requested local channels survived calibration and deployment. The logs show calibrator fits for all `11` local channels: `4` wildlife-tools, `5` Kornia, and both geometry channels.
- Geometry actually ran: validation and test logs explicitly show spot-artifact preparation, `local_mask_mode='spot'`, and both geometry channels at calibration, validation, and test time.
- Fusion interpretation: in [`weighted_sum.py`](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/fusion/weighted_sum.py), `alpha` is the local-fusion share on computed pairs. The fitted `alpha` range here (`0.834-0.950`) confirms the winning behavior is primarily local-driven rather than a global-only artifact.
- Error summary: none beyond the expected partial-submission backfill warning.

## Analysis

This experiment succeeds at the narrow question it asked. Earlier reviewed negatives said broad Salamander channel sets collapse when averaged naively: `SAL-22` all-matchers `equal_average` dropped to grouped mean `0.3490`, and `SAL-11` raw-plus-geometry `equal_average` collapsed even harder on fold `0`. Here, every weighted variant clears the square-pad fold-0 control family comfortably and all three beat the workspace A0 baseline by more than `0.40` ARI.

The optimizer comparison is useful but not dramatic. `random_dirichlet-1024-sparse` wins, but only by `+0.0101` ARI over `powell` and `+0.0199` over the default random-Dirichlet search. That is enough to pick a winner for the next stage, not enough to justify carrying the whole optimizer pack into broader confirmation work.

The bigger review caveat is now the clustering threshold, not the optimizer. All three variants landed on the maximum searched agglo threshold `0.45`. Since the selector is not biased toward the last grid entry, the experiment is telling us that the searched range is probably too low for this square-pad weighted regime. That means the current numbers are still decision-useful for choosing which branch to continue, but they should be read as lower-bound results from a clipped agglo search rather than as settled optima.

The weight pattern needs a narrower interpretation than the first review gave it. `spot_constellation` is the largest learned weight in every run, but the post-hoc channel probe suggests this does not mean the channel is intrinsically strong. Its calibrated scores are almost flat around `0.50`, so a large weight can act mainly as a shrinkage term inside the local simplex, damping more volatile channels and making the partition more conservative. That is consistent with the winning run's very high pairwise precision (`1.0`), moderate recall (`0.4556`), and threshold-ceiling behavior. So the real positive signal is still "learned weighting rescues the broad stack," but the current artifacts do not support the stronger claim that `spot_constellation` itself is the core discriminative driver.

That said, this does not close the Salamander default question. The current workspace leader is still the reviewed grouped-CV raw core-4 run at `0.4586`, and this experiment changed several things at once: square-pad preprocessing, full keypoint stack, geometry, and the weight-search regime. The fold-0 number is strong enough to justify promotion into the next round of evaluation, not strong enough to rewrite working knowledge yet.

## Knowledge Update

- Working-knowledge change required: no
- Why not: this experiment's own rule was fold-0 triage only. The result is strong enough to justify one grouped-CV confirmation run, but it is not broad enough to replace the reviewed grouped-CV Salamander defaults in `docs/concepts/working-knowledge.md`.

## Artifacts

| Type | Location |
|------|----------|
| Proposal | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/proposal.md` |
| Config directory | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/configs/` |
| Launch manifest | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/launches/default/launch_manifest.json` |
| Submitted jobs | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/launches/default/submitted_jobs.tsv` |
| Fold-0 outputs | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/fold_0/` |
| Status bundles | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/fold_0/*/_status/` |
| Shared runner logs | `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/slurm-ac26-sal17-run-28460.*`, `28461.*`, `28462.*` |
| Registry | `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/fold_0/experiment_registry.jsonl` |

## Next Steps

1. Before grouped CV, rerun only `agglo-random-dirichlet-1024-sparse` with an expanded agglo threshold grid above `0.45`.
2. In that rerun, treat the geometry-heavy weight pattern as suspicious rather than validated. A simple follow-up ablation is to zero or remove `spot_constellation` and see whether the current gain survives once the threshold ceiling is removed.
3. Keep `agglo-powell-control` and `agglo-random-dirichlet-default` as historical support, not as additional follow-up candidates unless the user explicitly wants control reruns.
4. If the expanded-grid rerun still looks strong, then move that single winner into grouped CV and compare it directly against the reviewed `SAL-21` raw core-4 leader before any working-knowledge update.
