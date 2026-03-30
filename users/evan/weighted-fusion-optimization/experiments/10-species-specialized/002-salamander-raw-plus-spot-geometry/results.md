# Results: 002-salamander-raw-plus-spot-geometry

**Status**: `valid`
**Date Completed**: 2026-03-16
**Author**: Codex
**Decision Impact**: reject equal-average spot-geometry additions on the current Salamander raw-ALIKED base; keep `raw-only` as the control and do not promote any `SAL-11` variant to CV on this protocol

## Summary

This discovery sweep is clean and decisively negative on the primary metric. The in-sweep `raw-only` control exactly reproduces the audited `008` fold-0 `tta-vflip` anchor at `ari_selected=0.3647`, while every spot-geometry variant regresses badly: `raw-plus-delaunay` reaches `0.2569`, `raw-plus-constellation` `0.2539`, `raw-plus-both-geometry` `0.2331`, and `geometry-only` `0.2222`.

The degradation is not a narrow threshold artifact. All four geometry variants also lose on Pairwise F1 and BCubed F1, and all four fragment the test clustering much harder than the control. The raw-plus-geometry variants increase test clusters from `290` to `484-612`, increase test singletons from `224` to `396-555`, and collapse the largest-cluster share from `0.3179` to `0.0073-0.0276`.

Cost/benefit is also unfavorable. Relative to the `raw-only` control, the raw-plus-geometry variants add roughly `48-51%` end-to-end runtime because they must build spot artifacts, yet they still lose `0.1078-0.1316` ARI. Under the current uncalibrated `equal_average` fusion, spot geometry should stay off the Salamander default path.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for Salamanders and does not include this repo's local-channel geometry stack.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports Salamander `ari_selected=0.1870`.
- Launch anchor for this experiment: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md` confirms the raw-base `tta-vflip` branch at 5-fold mean `ari_selected=0.2821`; `SAL-11` `raw-only` reproduces the exact fold-0 anchor value `0.3647`.
- Current best-known Salamander setting now: `experiments/05-local-matching/001-salamander-aliked-operating-point/results.md` confirms `le448-kp1536` at 5-fold mean `ari_selected=0.3141`. Since no geometry variant can even beat the older `008` fold-0 control, there is no case to retest these exact geometry settings on the newer `SAL-08` base.

## Key Metrics

### Primary Metric

| Variant | Fold-0 ARI | Delta vs `raw-only` | Delta vs workspace A0 | Rank | Notes |
|------|------------:|--------------------:|----------------------:|------|-------|
| `raw-only` | `0.3647` | `0.0000` | `+0.1777` | `1 / 5` | Exact in-sweep control; reproduces `008` fold-0 anchor |
| `raw-plus-delaunay` | `0.2569` | `-0.1078` | `+0.0699` | `2 / 5` | Best geometry challenger, but still far below control |
| `raw-plus-constellation` | `0.2539` | `-0.1108` | `+0.0669` | `3 / 5` | Slightly worse than `delaunay` |
| `raw-plus-both-geometry` | `0.2331` | `-0.1316` | `+0.0461` | `4 / 5` | Worst raw-plus-geometry variant |
| `geometry-only` | `0.2222` | `-0.1424` | `+0.0352` | `5 / 5` | Geometry has some standalone signal, but far too weak |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | Pred Clusters | Singleton Rate | Selected Threshold |
|------|-------------:|----------:|--------------:|---------------:|-------------------:|
| `raw-only` | `0.3802` | `0.6608` | `41` | `0.6585` | `0.92` |
| `raw-plus-delaunay` | `0.2703` | `0.6055` | `47` | `0.7872` | `0.90` |
| `raw-plus-constellation` | `0.2679` | `0.6007` | `46` | `0.7609` | `0.90` |
| `raw-plus-both-geometry` | `0.2540` | `0.5748` | `38` | `0.6316` | `0.85` |
| `geometry-only` | `0.2393` | `0.5797` | `43` | `0.7209` | `0.90` |

### Test Cluster Profile

| Variant | Test Clusters | Test Singletons | Max Cluster Size | Largest Cluster Share | Interpretation |
|------|---------------:|----------------:|-----------------:|----------------------:|----------------|
| `raw-only` | `290` | `224` | `219` | `0.3179` | Strongest and least fragmented result in this sweep |
| `raw-plus-constellation` | `484` | `396` | `19` | `0.0276` | Severe fragmentation |
| `raw-plus-delaunay` | `500` | `407` | `12` | `0.0174` | Severe fragmentation; slightly best geometry ARI |
| `raw-plus-both-geometry` | `612` | `555` | `5` | `0.0073` | Most fragmented by far |
| `geometry-only` | `445` | `346` | `27` | `0.0392` | Better than raw-plus-both on cluster shape, still poor overall |

### Runtime Cost

| Variant | Validation Time | Test Time | Approx Total | Delta vs `raw-only` |
|------|----------------:|----------:|-------------:|--------------------:|
| `raw-only` | `503.7s` | `1609.7s` | `2113.4s` | `0.0%` |
| `raw-plus-constellation` | `765.4s` | `2430.8s` | `3196.2s` | `+51.3%` |
| `raw-plus-delaunay` | `750.9s` | `2418.1s` | `3169.0s` | `+49.9%` |
| `raw-plus-both-geometry` | `739.3s` | `2395.7s` | `3135.0s` | `+48.4%` |
| `geometry-only` | `574.6s` | `1820.1s` | `2394.7s` | `+13.3%` |

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/config.yaml` |
| Generated config dir | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/generated_configs/` |
| Discovery output dir | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/` |
| Registry path | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/experiment_registry.jsonl` |
| Compare bundle | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/comparison_spot_geometry_variants.json` and `.md` |
| Job ID(s) | launcher `28113`; discovery array `28114_[0-4]`; compare `28115`; per-variant run logs are `28136` (`raw-only`), `28137` (`raw-plus-constellation`), `28138` (`raw-plus-delaunay`), `28140` (`raw-plus-both-geometry`), and `28114` (`geometry-only`) |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | discovery outer fold `0 / 5` with nested tuning inner fold `0 / 3` |
| Seed | `42` |

## Artifact Validity Checks

- Log health: `slurm-launch-28113.out`, `slurm-28114_*.out`, `slurm-compare-28115.out`, and the per-run `run-*.log` files show no `Traceback`, `ERROR`, or failed-run markers. The only recurring warnings are the expected `VIRTUAL_ENV` notice from `uv` and the expected partial-submission backfill message.
- Partial-dataset caveat: every `submission.csv` is Salamander-only and intentionally backfills `1720` missing benchmark rows with `cluster_error_0`. That is acceptable for Salamander discovery review and not acceptable for final submission use.
- Submission / summary integrity: each variant has `summary.json`, `submission.csv`, `experiment_registry.jsonl` coverage, `_status/final.json`, `_status/review_bundle.json`, and `done.ok`. All review bundles mark the runs `review_ready=true`.
- Comparison-bundle consistency: the ranking in `comparison_spot_geometry_variants.{json,md}` matches the per-run `summary.json` values and the registry. I also cross-checked the compare bundle's test-cluster counts against the actual `clusters.csv` files; all five variants match exactly.
- Reused outputs or stale artifacts: none detected. `launch_manifest.json`, `selected_variants.txt`, the generated-config manifest, registry entries, and run directories agree on the same five-variant sweep.
- Trust level: high for rejecting these geometry variants on the reviewed fold-0 protocol; medium for broader species-level claims because this experiment did not run grouped 5-fold CV.

## Pipeline QA

- Spot geometry actually ran. The geometry logs show spot artifacts being prepared, `local_mask_mode='spot'`, and the expected geometry channels being fused at validation and test time. This is a real negative result, not a no-op.
- The candidate graph is effectively unchanged, so the loss is not coming from a broadened search space. Validation pair counts stay fixed at `3702` across all variants, and test pair counts stay within `10214-10219`. The main change is downstream local-score fusion and clustering behavior.
- Reporting gap: `summary.json` underreports active local channels when spot geometry is enabled. For example, `geometry-only` reports `n_channels_wt=0` and `n_channels_kornia=0` even though the log shows two geometry channels were fused. Treat that as a provenance/reporting bug, not as evidence that the run failed.
- `raw-plus-both-geometry` is also unstable under refit. Its selected validation threshold is `0.85`, but the deployment refit writes `cluster_params.threshold=0.90` at the root summary. For ARI-first review, use `val.ari_selected` and `val.components_threshold`, not the refit `cluster_params`.

## Analysis

What worked best here is the thing this experiment was trying to beat: `raw-only`. Among the geometry challengers, `raw-plus-delaunay` is nominally best, but it is still down `0.1078` ARI and remains decisively non-competitive.

The result pattern is informative. `geometry-only` beating the old A0 workspace baseline (`0.2222` vs `0.1870`) says the spot-layout descriptors are not random noise; they carry some identity signal. But the moment they are averaged into the strong raw-ALIKED branch, ARI drops and fragmentation rises sharply. That points to a weighting/calibration problem more than a total absence of information.

The likely reason is straightforward: under uncalibrated `equal_average`, the current raw ALIKED signal is already strong, and the geometry channels are not reliable enough to deserve equal weight. `raw-plus-constellation` and `raw-plus-delaunay` move the system toward more singleton-heavy clusterings, which suggests the geometry similarities are suppressing edges the raw branch needs. `raw-plus-both-geometry` is the clearest version of that failure mode: it effectively gives two weaker geometry signals a majority share of the local fusion, and it collapses into `612` test clusters with `555` singletons.

There is also a cost story here. The raw-plus-geometry variants spend about `250s` building validation spot artifacts and about `800s` building test spot artifacts, which pushes runtime up by about half relative to the raw-only control. Since the best geometry challenger is still worse by more than `0.10` ARI, the current protocol fails both the ARI gate and the "worth the extra spot cost" gate from the proposal.

Important scope note: this is not the same question as the reviewed `005-salamander-spot-baseline-comparison` result. `005` tested spot-masked local matching and concluded that spot-only masking was not useful on that older base. `SAL-11` instead keeps the raw `wt_aliked_lg` branch unmasked and adds spot-derived geometry descriptors (`spot_constellation` / `spot_delaunay`) as separate local channels. So this result should be read as "equal-weight fusion of raw ALIKED plus spot geometry did not help," not as proof that spot geometry itself contains no Salamander identity signal.

The `geometry-only` branch is the main reason the idea is still worth revisiting: at `ari_selected=0.2222`, it is weak relative to the current control, but it still beats the old global-only workspace baseline (`0.1870`). That suggests the geometry descriptors are carrying some real signal. The more plausible interpretation is that the signal is too weak or too noisy to receive equal local weight beside raw ALIKED. With `equal_average` and rank normalization, `raw-plus-constellation` and `raw-plus-delaunay` give geometry roughly half of the local vote, and `raw-plus-both-geometry` gives the two geometry channels roughly two-thirds of the local vote. That is likely too aggressive for descriptors built from noisy spot masks and coarse layout summaries.

The practical conclusion is narrow but strong: on the current Salamander stack, spot geometry should not be fused into the default path via uncalibrated equal averaging. If this idea is revisited, it should be because the fusion method changes materially, not because these exact discovery artifacts need another confirmation run.

## Knowledge Update

- Working-knowledge change required: no
- Why: this experiment's own decision rule said not to promote from discovery alone, and the reviewed result is a single-fold negative on the current equal-average protocol rather than a new default. Record it here and in `STATUS.md`, but do not update `docs/concepts/working-knowledge.md`.

## Artifacts

| Type | Location |
|------|----------|
| Base config | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/config.yaml` |
| Generated config manifest | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/generated_configs/manifest.json` |
| Launch manifest | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/launch_manifest.json` |
| Registry | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/experiment_registry.jsonl` |
| Compare bundle | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/comparison_spot_geometry_variants.json` and `.md` |
| Per-run outputs | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/{raw-only,raw-plus-constellation,raw-plus-delaunay,raw-plus-both-geometry,geometry-only}/` |
| Launcher / compare logs | `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/slurm-launch-28113.out` and `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/slurm-compare-28115.out` |

## Next Steps

- Do not send any `SAL-11` variant to grouped CV on the current protocol.
- If spot geometry is revisited, make it a new experiment that changes fusion/scoring materially: for example `powell_linear` or `xgboost` fusion on top of the current raw ALIKED control, with one geometry channel at a time before retrying the two-channel blend.
- Treat the right follow-up question as "can geometry help as a weak learned feature?" rather than "should geometry be a co-equal local channel under equal averaging?"
- Fix the run-summary provenance gap so geometry-enabled runs report their active local-channel counts clearly.
