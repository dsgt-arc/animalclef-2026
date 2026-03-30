# Deep Research: Salamander WildFusion-Style Local Matching, Calibration, and Fusion Plan

**Date**: 2026-03-17
**Scope**: `users/evan/weighted-fusion-optimization`
**Primary Objective**: show which local matcher stacks actually improve Salamander `ari_selected` from a fixed baseline, and in what order they should be tested

## Executive Conclusions

- Do not jump straight into a full factorial `matcher x calibration x fusion` sweep. The rigorous path is staged: shortlist budget first, single-channel matcher ranking second, calibration third, weighted multi-channel fusion last.
- For the causal "what improves over baseline?" story, the clean anchor is the raw A0 branch from `SAL-16`, not the already-optimized `SAL-08` production stack.
- The public 2025 priors align on one point: the biggest gain came from adding calibrated local verification to a fixed global shortlist, not from later meta-models or species-specialized fine-tuning.
- At the time this note was written, `powell_linear` was only a real weighting test when `clustering.method=agglo`. As of the 2026-03-18 `src/` update, the canonical weighted path is backend-agnostic `fusion.method=linear`.
- The repo already supports the wildlife-tools WildFusion family you asked for: `wt_sift_lg`, `wt_disk_lg`, `wt_aliked_lg`, and `wt_loftr`. It also supports Kornia `DISK` and `KeyNet` with `AdaLAM` or `SMNN`.
- The repo does **not** yet support `kornia + LightGlue`. The clean first code extension is `kornia_disk_lg`; `KeyNet + LightGlue` is not an obvious first target from the official Kornia docs.

## What The Sources Say

| Source | What matters for this repo | Consequence |
|---|---|---|
| WildFusion paper (`arXiv:2408.12934`) | calibrated fusion of global and local similarities is the central design prior | test calibration and fusion only after a credible single-channel base exists |
| AnimalCLEF 2025 overview (`paper_248`) | DataBoom and webmaking were complementary; DataBoom was more consistent, webmaking won Salamander | use the winner structure as a search order, not as a drop-in stack |
| DataBoom 1st place (`paper_251`) | shortlist-first pipeline, multiple local descriptor/matcher branches, weighted bagging, Salamander cleanup/segmentation, `B=50` shortlist | keep shortlist choice explicit and do not bury it inside later matcher sweeps |
| webmaking 2nd place (`paper_253`) | WildFusion with `SuperPoint-LG`, `ALIKE-LG`, `DISK-LG`, `SIFT-LG`, `LoFTR`; isotonic calibration; linear fusion; later XGBoost | first reproduce the WildFusion-style stage before spending time on heavier learned fusion |
| dongyeonkim10 44th place (`paper_245`) | Salamander-specific orientation handling and TTA are real public priors | useful later, but not the first next step for this causal local-matcher ladder |
| Tim Riggins 7th place (`paper_249`) | pretrained features plus local match features plus a learned pairwise model can work without backbone retraining | `logistic` and `xgboost` are justified later-stage follow-ups after the simple fusion baselines |
| wildlife-tools repo/docs | local feature extraction, calibration, and WildFusion-style similarity fusion are intended parts of the toolchain | the wildlife-tools family is the cleanest "run now" path for your requested comparison |
| Kornia feature docs | `DISK-LightGlue` is the strongest official outdoor prior; `AdaLAM` is a viable geometry-aware baseline; `LoFTR` is slower and detector-free | compare Kornia `DISK` against both a Kornia matcher and LightGlue, but LightGlue needs repo work first |

## Current Repo Reality

### Already runnable

- Wildlife-tools LightGlue family:
  - `wt_sift_lg`
  - `wt_disk_lg`
  - `wt_aliked_lg`
  - `wt_superpoint_lg`
  - `wt_loftr`
- Kornia local channels:
  - `kornia_keynet_adalam`
  - `kornia_keynet_smnn`
  - `kornia_disk_adalam`
  - `kornia_disk_smnn`
- Calibration methods:
  - `none`
  - `platt`
  - `isotonic`
- Fusion methods:
  - `equal_average`
  - `powell_linear`
  - `logistic`
  - `xgboost`

### Important caveats

- Historical note: before the 2026-03-18 fusion refactor, `powell_linear` only optimized weights when `clustering.method=agglo`. That limitation no longer applies to current `src/`.
- `wildfusion_average` is not a separate implementation in current `src/`; it resolves to the same path as `equal_average`.
- `wt_loftr` is a constrained path in this repo: grayscale `192x192`, `pretrained="outdoor"`, `apply_fine=false`. Treat it as a slow challenger, not a broad tuning surface.
- `kornia + LightGlue` is missing today. If you want that comparison, add `kornia_disk_lg` first.

## Recommended Salamander-Only Search Order

### Phase 0: pick the shortlist budget branch

Use `SAL-16` first.

- Run `k=50 / b=50`
- Run `k=300 / b=300`
- Choose exactly one branch as the local-matching base for everything that follows

Reason:

- DataBoom explicitly used a small top-`B` shortlist.
- webmaking used `K=300` retrieval before later refinement.
- If you change shortlist density and matcher at the same time, you will not know what caused the ARI delta.

### Phase 1: single-channel pair-benchmark screen on the chosen A0 branch

Purpose:

- prune obviously weak or unstable local channels before full ARI sweeps
- keep exact runtime-per-pair valid by using one local channel per run

Channels to screen first:

- `wt_sift_lg`
- `wt_disk_lg`
- `wt_aliked_lg`
- `wt_loftr`
- optional completeness arm: `wt_superpoint_lg`

Keep fixed:

- the winning `k/b` branch from `SAL-16`
- raw A0 preprocessing
- `megadescriptor-l-384`
- `local.match_score_mode=match_ratio`
- one local channel per run

Promote:

- top `2-3` channels by `pr_auc`
- one runtime-efficient close challenger if it is nearly tied

### Phase 2: fold-0 ARI discovery for each wildlife-tools channel

Purpose:

- answer the user’s causal question directly: "does this matcher improve ARI over baseline?"

For each promoted wildlife-tools channel, run:

- `calibration.method=none`
- `calibration.method=platt`
- `calibration.method=isotonic`

Keep fixed:

- the winning `SAL-16` shortlist branch
- `local.local_resize_long_edge=384`
- `local.local_max_kp=1024`
- `local.match_score_mode=match_ratio`
- `fusion.method=equal_average`
- `fusion.alpha_initial=0.5`
- `fusion.uncalibrated_local_normalization=rank`
- same clustering backend and threshold grid as the A0 branch

Recommended calibration settings for this comparison:

- `positive_pairs_per_id: 8`
- `hard_negative_ratio: 0.5`
- `min_pairs_per_channel: 100`
- keep the same `dataset_caps` across all calibration methods

Why these settings:

- they preserve comparability across `none`, `platt`, and `isotonic`
- `platt` is the lower-variance calibrator
- `isotonic` is flexible enough to be worth checking, but only after ensuring enough calibration pairs

Promotion rule:

- a channel only advances if it beats the no-local A0 control on `ari_selected`
- a calibration method only advances if it improves ARI or clearly reduces merge risk without losing ARI materially

### Phase 3: weighted fusion only after single-channel winners are known

Purpose:

- test the actual WildFusion-style question: does combining local channels beat the best single local channel?

Run only on finalists:

- best single channel
- best diverse pair
- best diverse triple, only if the pair already looks useful

Compare:

- `fusion.method=equal_average`
- `fusion.method=powell_linear`

Recommended first backend:

- start with `clustering.method=agglo` for comparability with older winner-style ladders, then broaden if backend choice is part of the question

Optional later stage:

- `fusion.method=logistic`
- `fusion.method=xgboost`

Interpretation rule:

- if `equal_average` wins, your channel ranking is already doing the work
- if `powell_linear` wins, the matchers are complementary but not equally reliable
- if `logistic` or `xgboost` wins, learned pairwise fusion is justified, but only after the simple baselines already show value

### Phase 4: confirm only finalists with 5-fold CV

Do not 5-fold every channel.

Confirm only:

- best single wildlife-tools channel
- best calibration variant of that channel
- best weighted multi-channel fusion, if it beat the single-channel winner on fold 0

## Kornia Plan

### What you can run now

Compare current Kornia matcher families on the same chosen A0 shortlist branch:

- `kornia_keynet_adalam`
- `kornia_keynet_smnn`
- `kornia_disk_adalam`
- `kornia_disk_smnn`

Use the same calibration ladder as wildlife-tools:

- `none`
- `platt`
- `isotonic`

### What still needs code

If you want the exact comparison "Kornia descriptor + LightGlue" versus "Kornia descriptor + Kornia matcher", add:

- `kornia_disk_lg`

Why `DISK` first:

- the official Kornia docs specifically recommend `DISK-LightGlue` for outdoor scenes
- the repo already has a `DISK` extractor path
- this is the cleanest apples-to-apples comparison against `kornia_disk_adalam` and `kornia_disk_smnn`

What not to do first:

- do not start with a speculative `KeyNet + LightGlue` implementation
- do not add multi-channel Kornia fusion before a single Kornia branch has shown ARI value

## Concrete Run Ladder

1. Finish `SAL-16` and choose `50/50` or `300/300`.
2. On that winning branch, run Salamander-only `pair-bench` single-channel wildlife-tools variants.
3. Run fold-0 ARI discovery for each wildlife-tools channel with `calibration=none`.
4. Run the same wildlife-tools channels with `calibration=platt`.
5. Run the same wildlife-tools channels with `calibration=isotonic`.
6. Promote the best wildlife-tools single-channel winner.
7. Run current Kornia single-channel ARI discovery with `none/platt/isotonic`.
8. If Kornia still matters after that, implement `kornia_disk_lg`.
9. Compare `kornia_disk_lg` vs `kornia_disk_adalam` vs `kornia_disk_smnn` on the same branch.
10. Build a finalist pair and finalist triple only after single-channel winners are known.
11. Compare `equal_average` vs weighted linear fusion, starting on `agglo` for comparability.
12. Only if needed, test `logistic` and `xgboost`.
13. 5-fold confirm the winning single-channel config and the winning fused config.
14. After the causal A0 ladder is clear, repeat only the strongest winner on the current production Salamander stack if your goal shifts from explanation to absolute ARI.

## Decision Rules

- If a matcher wins on pair-benchmark but not on ARI, shortlist quality or clustering is likely the bottleneck.
- If `platt` helps but `isotonic` does not, the channel likely benefits from calibration but does not have enough stable pair support for a flexible calibrator.
- If `powell_linear` helps, do not interpret that as "more channels are always better." Interpret it as "some channels are useful, but they need unequal weighting."
- If a channel only helps on the optimized `SAL-08` stack and not on A0, it is an optimization-layer gain, not a baseline-to-improvement proof step.

## Sources

- AnimalCLEF 2025 overview: https://ceur-ws.org/Vol-4038/paper_248.pdf
- DataBoom 1st place: https://ceur-ws.org/Vol-4038/paper_251.pdf
- webmaking 2nd place: https://ceur-ws.org/Vol-4038/paper_253.pdf
- dongyeonkim10 44th place: https://ceur-ws.org/Vol-4038/paper_245.pdf
- Tim Riggins 7th place: https://ceur-ws.org/Vol-4038/paper_249.pdf
- WildFusion paper: https://arxiv.org/abs/2408.12934
- wildlife-tools repository: https://github.com/WildlifeDatasets/wildlife-tools
- Kornia feature docs: https://kornia.readthedocs.io/en/stable/feature.html
