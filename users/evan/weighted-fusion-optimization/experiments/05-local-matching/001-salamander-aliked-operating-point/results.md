# Results: 001-salamander-aliked-operating-point

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: adopt `le448-kp1536` as the current Salamander ARI comparison anchor; keep `le448-kp2048` and `le448-kp3072` as reviewed but non-promoted finalists; do not spend more budget on higher ALIKED keypoint caps in this branch unless the matcher or scoring setup changes.

## Summary

`SAL-08` is now fully reviewable. The scratch-backed rerun (`28248` / `28249` / `28250`) produced a complete 5-variant cross-validation bundle, and the strongest reviewed setting is `le448-kp1536` with mean `ari_selected=0.3141`.

That is a real improvement over the previous reviewed Salamander default from `008` `tta-vflip` (`0.2821`, `+0.0320`) and over the workspace Salamander baseline (`0.1870`, `+0.1271`). The discovery and CV results together show a clear pattern: increasing local image scale from `384` to `448` helps, but pushing ALIKED keypoints past `1536` does not improve mean CV ARI and instead shifts the pipeline toward either over-fragmentation (`2048`) or higher fold variance (`3072`).

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for `SalamanderID2025`; this experiment instead evaluates the repo's Salamander stack with `sam3_masked_rgb_square_pad`, `tta_vflip`, and one `wt_aliked_lg` local channel.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports Salamander `ari_selected=0.1870`.
- Previous best-known reviewed Salamander setting: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md` reports 5-fold mean `ari_selected=0.2821` for `tta-vflip`.

## Key Metrics

### Primary Metric

| Variant | Mean ARI | Std | Delta vs `008` `tta-vflip` | Delta vs winner | Fold-best count | Notes |
|------|---------:|----:|----------------------------:|----------------:|----------------:|-------|
| `le448-kp1536` | `0.3141` | `0.0646` | `+0.0320` | `0.0000` | `1` win + `1` tie | Best mean ARI |
| `le448-kp3072` | `0.3082` | `0.0731` | `+0.0261` | `-0.0059` | `2` wins + `1` tie | Strong peaks, less stable |
| `le448-kp2048` | `0.3034` | `0.0576` | `+0.0213` | `-0.0106` | `2` wins | Too precision-heavy overall |
| `le384-kp1536` | `0.2896` | `0.0751` | `+0.0075` | `-0.0244` | `0` | Better than the exact control, but not enough |
| `le384-kp1024` | `0.2821` | `0.0640` | `0.0000` | `-0.0320` | `0` | Exact reviewed control reproduction |

### Secondary Metrics

| Variant | Pairwise F1 | Pairwise Precision | Pairwise Recall | BCubed F1 | Singleton Rate | Pred Clusters | Seconds/Fold |
|------|-------------:|-------------------:|----------------:|----------:|---------------:|--------------:|-------------:|
| `le448-kp1536` | `0.3305` | `0.7230` | `0.2191` | `0.5966` | `0.7064` | `46.6` | `2136.1` |
| `le448-kp3072` | `0.3247` | `0.7039` | `0.2140` | `0.5966` | `0.7111` | `47.0` | `2191.7` |
| `le448-kp2048` | `0.3155` | `0.8713` | `0.1959` | `0.5925` | `0.7348` | `49.6` | `2173.0` |
| `le384-kp1536` | `0.3028` | `0.7606` | `0.1899` | `0.5851` | `0.7198` | `48.6` | `2131.3` |
| `le384-kp1024` | `0.3004` | `0.6302` | `0.2018` | `0.5805` | `0.6882` | `45.6` | `2106.3` |

### Discovery Pattern

Phase A discovery already pointed in the same direction as the final CV bundle:

- mean fold-0 ARI by `local_resize_long_edge`
  - `320`: `0.3696`
  - `384`: `0.3674`
  - `448`: `0.3814`
  - `512`: `0.3479`
- mean fold-0 ARI by `local_max_kp`
  - `768`: `0.3580`
  - `1024`: `0.3613`
  - `1536`: `0.3804`

That made `448 / 1536` the right finalist before the grouped-CV rerun, and the rerun confirmed it.

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/05-local-matching/001-salamander-aliked-operating-point/config.yaml` |
| Discovery output dir | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/discovery/` |
| CV output dir | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/cross_val/` |
| Comparison bundle | `artifacts/cross_val/comparison_phase_a_cv_variants.json` and `.md` |
| Winning config | `artifacts/cross_val/generated_configs/le448-kp1536.yaml` |
| Winning summary | `artifacts/cross_val/le448-kp1536/cv_summary.json` |
| Job ID(s) | discovery `28108` / `28109_[0-11]` / `28110`; failed CV `28147` / `28149_[0-4]` / `28150`; reviewed replacement CV `28248` / `28249` / `28250` with later finisher jobs `28251`, `28252`, `28258`, `28259` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / folds | `identity_group_kfold`, outer folds `0..4`, nested tuning inner fold `0/3` |
| Seed | `42` |

## Artifact Validity Checks

- Log health: clean. The winner log `run-28258.log`, the peer logs `run-28251.log`, `run-28252.log`, `run-28259.log`, `run-28249.log`, and `compare-28250.log` show no `Traceback`, `ImportError`, or disk-space failure.
- Partial-dataset caveat: yes. Every fold is Salamander-only, so fold submissions intentionally backfill missing benchmark rows with `cluster_error_0`. That is acceptable for local validation and not acceptable for a final competition submission.
- Current-run integrity: good. Each finalist root contains `cv_summary.json`, `experiment_registry.jsonl`, `fold_0..4/`, and `_status/done.ok`.
- Reused outputs or stale artifacts: historical stale reruns still exist in logs, but the currently reviewed bundle is the fresh `28248` / `28249` / `28250` artifact set and is internally consistent.
- Status contract integrity: bad at the variant-root level. `_status/review_bundle.json` still reports `review_ready=false` and missing root `summary.json` / `submission.csv` because the monitoring contract expects single-run artifacts, not `cv_summary.json` plus fold outputs.
- Minor shortlist drift caveat: pair counts differ by only `5-11` edges across some finalist runs even though the global branch is nominally fixed. That suggests small rerun-time nondeterminism in the global shortlist, but the drift is far smaller than the observed ARI gaps and does not change the ranking.
- Trust level: high for ARI-first selection among the reviewed `SAL-08` finalists.

## Pipeline QA

- Config/registry consistency: the executed configs are the intended `SAL-08` variants and the per-variant roots each wrote `experiment_registry.jsonl`, but cross-val currently loses `config_path` provenance inside fold-level pipeline outputs because `run_cross_validation()` does not pass `config_path` through to `run_pipeline()`.
- Evaluation protocol: good. All variants use the same Salamander-only grouped outer-fold protocol with nested tuning enabled.
- Monitoring bug: grouped-CV variant roots still write launcher-style `_status/final.json` and `_status/review_bundle.json` files with null artifact paths because the runtime-status contract expects root `summary.json` / `submission.csv` instead of `cv_summary.json`.
- Error summary: no run-level execution error in the reviewed replacement bundle; the main issue is review-status misclassification, not experiment correctness.

## Analysis

### Why `448 / 1536` beat `384 / 1536`

The strongest effect in this experiment is image scale, not raw graph density. Moving from `384 / 1536` to `448 / 1536` improves mean ARI from `0.2896` to `0.3141` (`+0.0244`) while adding only about `4.8` seconds per fold. Pairwise recall rises from `0.1899` to `0.2191`, BCubed recall rises from `0.4261` to `0.4446`, singleton rate drops from `0.7198` to `0.7064`, and mean predicted clusters drop from `48.6` to `46.6`.

The shortlist and graph size barely move, so this was not a "more pairs" win. It was a better local-ranking win. That is consistent with the official ALIKED prior: ALIKED exposes a real top-`K` detector operating point and is meant to trade local detail against robustness, not just to emit a fixed descriptor set. In this pipeline, `448` appears to preserve more useful Salamander texture than `384` without pushing into the noisier `512` regime that already lost in discovery.

### Why `448 / 1536` beat `448 / 2048`

`448 / 2048` is the clearest example of "more keypoints" hurting mean ARI even though the run still looks superficially strong. Compared with `448 / 1536`, it has much higher pairwise precision (`0.8713` vs `0.7230`) but lower pairwise recall (`0.1959` vs `0.2191`), lower BCubed recall (`0.4301` vs `0.4446`), more predicted clusters (`49.6` vs `46.6`), and a higher singleton rate (`0.7348` vs `0.7064`). ARI drops by `0.0106`.

The code path explains why that pattern is plausible. In this workspace:

- wildlife-tools `AlikedExtractor` is instantiated with `detection_threshold=0.0`, `force_num_keypoints=True`, and the configured `max_num_keypoints`
- `match_score_mode=match_ratio` divides the matched-count score by `min(feature_counts[i], feature_counts[j])`
- wildlife-tools `MatchLightGlue` disables LightGlue's adaptive width and depth pruning via `width_confidence=-1` and `depth_confidence=-1`

That means higher `local_max_kp` does two things at once here: it forces in more lower-confidence detections and it raises the denominator of the ratio score. If the number of true correspondences does not grow proportionally, the local score becomes more conservative, which is exactly what the metrics show. Fold `4` makes the failure mode concrete: `448 / 1536` tuned down to threshold `0.90` and reached `ari_selected=0.2445`, while `448 / 2048` stayed at `0.92`, produced `44` clusters with `84.1%` singletons, and fell to `0.2206`.

### Why `448 / 1536` still beat `448 / 3072`

`448 / 3072` is not a collapse. It wins folds `0` and `2`, ties fold `4`, and finishes second on mean ARI at `0.3082`. But it does not improve the average and costs more runtime (`+55.6` seconds per fold over `448 / 1536`).

The practical difference is variance. `3072` produces sharper peaks on the easiest folds, but the extra points do not convert into a better average pair ranking across all five splits. Pairwise F1 drops from `0.3305` to `0.3247`, pairwise recall drops from `0.2191` to `0.2140`, singleton rate ticks up slightly, and the ARI standard deviation is higher (`0.0731` vs `0.0646`). With LightGlue adaptivity already disabled in wildlife-tools, this workspace is already closer to the max-accuracy/no-pruning regime described in the official LightGlue README than to the adaptive default. On this Salamander stack, `1536` is the point where the extra detail is still helping more than the extra clutter.

### External Context

The official LightGlue README says the default configuration is a speed/accuracy tradeoff and that maximum accuracy uses more keypoints with adaptive pruning disabled. The official ALIKED repo exposes `top_k` and `n_limit` as genuine operating-point controls, and the WildFusion paper argues that the main gains come from improving fused similarity quality rather than from downstream graph tricks. Those priors fit this bundle well: the gain here came from a better local operating point, but once `448 / 1536` was found, larger ALIKED budgets stopped buying better fused similarity.

Useful local reference note: `docs/references/literature/local-matching/keypoint-budget-guidance-lightglue-aliked-wildfusion.md`

## Knowledge Update

- Working-knowledge change required: yes
- Update made in this task:
  - `docs/concepts/working-knowledge.md` Salamander species row now points to `SAL-08` `le448-kp1536` as the current best-known Salamander setting.
  - `SalamanderID2025 / TTA on Square-Pad Raw ALIKED Base` now records `448 / 1536` on top of `tta_vflip` as the reviewed current-best branch.
  - `SalamanderID2025 / ALIKED Operating Point on TTA Base` now records the durable conclusion that `448 / 1536` beats `448 / 2048` and `448 / 3072` on mean CV ARI.

## Artifacts

| Type | Location |
|------|----------|
| Discovery comparison | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/discovery/comparison_phase_a_variants.json` |
| CV comparison | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/cross_val/comparison_phase_a_cv_variants.json` |
| Winner config | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/cross_val/generated_configs/le448-kp1536.yaml` |
| Winner CV summary | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/cross_val/le448-kp1536/cv_summary.json` |
| Winner logs | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/cross_val/le448-kp1536/run-28258.log` |
| Root compare log | `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/cross_val/compare-28250.log` |
| External-context note | `docs/references/literature/local-matching/keypoint-budget-guidance-lightglue-aliked-wildfusion.md` |

## Next Steps

- Use `SAL-08` `le448-kp1536` as the Salamander default comparison anchor for ARI-first follow-up work.
- Do not expand this ALIKED-only keypoint sweep to `4096+` under the current matcher/scoring setup; the reviewed curve is already flattening.
- If local-matching budget remains available, spend it on descriptor diversity (`wt_disk_lg`, `wt_sift_lg`), calibration/fusion, or pair-benchmark pruning rather than on larger ALIKED caps.
- Fix the grouped-CV status contract so successful variant roots surface `cv_summary.json`, fold outputs, and config provenance correctly.
