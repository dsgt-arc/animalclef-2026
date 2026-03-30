# Deep Research: Matcher, Descriptor, and Keypoint-Budget Search for Maximum ARI

**Date**: 2026-03-15
**Scope**: `users/evan/weighted-fusion-optimization`
**Primary Objective**: maximize `ari_selected`

## Executive Conclusions

- There is not enough evidence to assume one universal best matcher-descriptor pair across Lynx, Salamander, and SeaTurtle. The public 2025 winner and this repo's current results both point toward species-specific optima.
- The strongest public prior is still the DataBoom recipe: improve global shortlist quality, rescore only top candidates with several local matchers, fuse carefully, and keep Salamander segmentation in the loop.
- The current repo already supports almost the full first-round public search space through wildlife-tools and Kornia. The shortest path to better ARI is a staged experiment program, not major code churn.
- The right answer to "how many keypoints should I use?" is empirical and species-specific. The correct search is a bounded ladder, not "always more."
- TexasHornedLizards remains the blind spot: there is no local train ARI, so the final best overall competition stack cannot be proven locally without some public-LB risk management.

## What The Sources Actually Say

| Source | What it says | Consequence for this repo |
|---|---|---|
| DataBoom 1st place 2025 | winning stack was global shortlist -> multiple local matchers -> weighted fusion -> thresholding; switched shortlist embedder to `miewid-msv3`; used Salamander segmentation; expanded local stack with Kornia | search should optimize the whole retrieval-local-fusion chain, not only one matcher |
| LightGlue docs | supports `SuperPoint`, `DISK`, `ALIKED`, `SIFT`; default examples use `2048` keypoints; `1024` is the official speed-oriented example; behavior changes around `1536` keypoints due to pruning overhead | use `512-2048` as the main wildlife-tools keypoint sweep and benchmark runtime on current hardware |
| ALIKED docs | robust detector-based local features; supports top-`K`, threshold mode, and multiple model variants including a rotation-aware one | current ALIKED sweeps are valid but not exhaustive; exposing model variants is a good second-stage code task if ALIKED remains near the top |
| wildlife-tools docs | local feature families already include `SuperPoint`, `ALIKED`, `DISK`, `SIFT`, `LightGlue`, and efficient `LoFTR`; WildFusion and calibration are intended parts of the stack | most first-round research is `config-only`; pair-benchmark should prune the space before CV |
| Kornia docs | strong outdoor priors for `DISK-LightGlue`; `AdaLAM` remains a solid affine-aware baseline; `LoFTR` is a slower detector-free specialist | Kornia channels must be in the first bakeoff, especially for SeaTurtle and Lynx |

## Current Workspace Position

| Species | Current reviewed anchor | What is already known |
|---|---|---|
| LynxID2025 | Miew global-only baseline | local matcher winner unknown; Miew is current global retrieval anchor |
| SalamanderID2025 | segmented square-pad + `wt_aliked_lg` + `match_ratio` + `tta_vflip` | ALIKED is currently the best reviewed local prior, but the wider descriptor space is not settled |
| SeaTurtleID2022 | Mega global-only baseline | local matcher winner unknown; this is the largest opportunity gap |
| TexasHornedLizards | no ARI-backed local choice | final overall submission choice must include public-LB or transfer-based risk control |

## Source Alignment Notes

These points come from auditing `src/animalclef_pipeline`, not from the papers.

- Channel surface:
  - wildlife-tools channels implemented: `wt_superpoint_lg`, `wt_aliked_lg`, `wt_disk_lg`, `wt_sift_lg`, `wt_loftr`
  - Kornia channels implemented: `kornia_keynet_adalam`, `kornia_keynet_smnn`, `kornia_disk_adalam`, `kornia_disk_smnn`
- Config safety:
  - local channel names are now validated in `PipelineConfig.validate()` so typos no longer silently drop a matcher.
- Pair-benchmark scope:
  - pair-benchmark samples from retrieval candidate pairs, not from all possible image pairs.
  - consequence: use it to prune channels, not to make final statements about absolute matcher quality.
- Fusion caveats:
  - Historical note: before the 2026-03-18 fusion refactor, `powell_linear` only truly optimized when `clustering.method=agglo`.
  - Current `src/` supports backend-agnostic weighted linear fusion through canonical `fusion.method=linear` with `fusion.optimizer=powell`.
  - `wildfusion_average` is currently implemented the same way as `equal_average` in `fit_fusion_model`; treat them as one behavior until that changes.
- LoFTR caveat:
  - the current `wt_loftr` path is hardcoded to grayscale `192x192`, `pretrained="outdoor"`, and `apply_fine=False`.
  - consequence: LoFTR is a useful challenger, but not yet a rich tuning surface in this repo.
- LightGlue caveat:
  - keypoint budget is configurable, but LightGlue-specific knobs such as pruning thresholds and confidence thresholds are not yet exposed through config.

## Keypoint-Budget Recommendation

There is no defensible single answer before experiments, but there is a defensible search ladder.

### Wildlife-tools channels

- Main sweep: `local.local_max_kp = 512, 768, 1024, 1536, 2048`
- Finalist-only extension: `3072`
- Hold `local.local_resize_long_edge = 512` while sweeping keypoints first

### Kornia channels

- Main sweep: `local.kornia_max_kp = 1024, 2048, 3072`
- Hold `local.local_resize_long_edge = 512` while sweeping keypoints first

### Shared image-scale ladder

- `local.local_resize_long_edge = 384, 448, 512, 640`

### Stop Rules

- Stop increasing keypoints for a species-channel pair if pair-benchmark improves but full CV ARI fails to improve by at least `0.005` across two consecutive higher-budget settings.
- Treat any setting with materially worse runtime and no ARI gain as dominated.
- Only open the `3072+` region if the corresponding `2048` setting is already a species finalist.

## Rigorous Experiment Program

### Phase 0: Repro Anchors

Goal: freeze the right controls before broadening the search.

- Lynx anchor: [experiments/01-baseline/002-baseline-miew](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew)
- Salamander anchor: [experiments/02-preprocessing/008-salamander-squarepad-tta-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep)
- SeaTurtle anchor: [experiments/01-baseline/001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor)

Promotion rule:

- Do not compare matcher variants against stale or mixed anchors.
- For species-specific studies, keep all unrelated stages fixed.

### Phase 1: Cross-Species Pair-Benchmark Channel Ranking

Goal: rank local channels cheaply before spending full CV budget.

Use `python -m animalclef_pipeline pair-bench` with one single-channel config per `species x channel`:

- wildlife-tools:
  - `wt_aliked_lg`
  - `wt_superpoint_lg`
  - `wt_disk_lg`
  - `wt_sift_lg`
- Kornia:
  - `kornia_keynet_adalam`
  - `kornia_keynet_smnn`
  - `kornia_disk_adalam`
  - `kornia_disk_smnn`

Run `wt_loftr` separately as a slower specialist stage after the fast bakeoff.

Rationale:

- the current audited runner only reports exact local runtime when exactly one local channel is active
- multi-channel pair-benchmark runs are still useful for rough quality checks, but they are not rigorous enough for timing-based pruning

Capture:

- `pr_auc`
- `roc_auc`
- `matcher_runtime_seconds_per_pair`
- finite-score rate
- positive and negative score separation

Promotion rule:

- Keep the top `3` channels per species by `pr_auc`.
- Also keep one runtime-efficient challenger if it is within `0.01` `pr_auc` of the leaders.
- Only move `LoFTR` forward if it is clearly competitive on pair-benchmark or solves a visible failure mode in qualitative review.

### Phase 2: Species-Level Single-Channel Operating-Point Search

Goal: answer "which matcher-descriptor pair is best?" before testing combinations.

Do this separately per promoted channel and species, in three sub-stages:

1. Keypoint sweep at fixed `local_resize_long_edge = 512`
2. Resize sweep at best keypoint setting
3. Score-mode sweep:
   - `local.match_score_mode = matches`
   - `local.match_score_mode = match_ratio`
   - for wildlife-tools finalists, threshold sweep on `count_thresholds = [0.25], [0.30], [0.35], [0.40]`

Use single-species full CV for promotion, not pair-benchmark alone.

Promotion rule:

- A species-channel operating point becomes a finalist only if it beats the species anchor on mean ARI, or matches within `0.005` while clearly reducing runtime or merge risk.

### Phase 3: Retrieval Shortlist, Gating, and Rerank Interaction

Goal: determine whether local channels are limited by retrieval recall rather than by the matcher itself.

Sweep around the DataBoom prior `B = 50`:

- `retrieval.k / retrieval.b`
  - `50 / 50`
  - `100 / 50`
  - `150 / 75`
  - `200 / 100`
- rerank:
  - `none`
  - `k_reciprocal_jaccard (k1=20, k2=6, lambda=0.3)`
  - `k_reciprocal_jaccard (k1=40, k2=10, lambda=0.3)`
- gating:
  - `off`
  - `low=0.15 high=0.85`
  - `low=0.20 high=0.90`

Capture:

- ARI first
- largest-cluster share
- singleton rate
- pair-benchmark recall coverage if retrieval materially changes

Promotion rule:

- Only keep shortlist settings that improve or preserve ARI while keeping cluster safety reasonable.

### Phase 4: Multi-Channel Fusion Search

Goal: test whether the public-winner intuition of several local channels actually beats the best single local channel under ARI.

Candidate channel sets per species:

- best single channel
- best pair
- best pair plus strongest diverse third channel

Fusion/calibration matrix:

- `calibration.method = none, platt, isotonic`
- `fusion.method = equal_average, linear`
- for weighted linear fusion, start with `fusion.optimizer = powell`; legacy `powell_linear` remains a backward-compatible alias
- second stage only if the first stage is promising:
  - `fusion.method = logistic`
  - `fusion.method = xgboost` if dependency is available

Promotion rule:

- Do not keep a multi-channel stack unless it beats the best single-channel ARI on mean CV.

### Phase 5: Clustering Backend Search

Goal: make sure a good matcher stack is not being undercut by the wrong graph-to-cluster backend.

Sweep:

- `components` with dense threshold grid around the current best region
- `agglo`
- `leiden` if dependency is available
- `hdbscan` as a challenger only after a strong fused matrix exists

Promotion rule:

- Backend changes are valid only if they improve ARI under fair threshold sweeps.

### Phase 6: Global Backbone Interplay

Goal: answer whether the best local stack wants `MegaDescriptor`, `MiewID`, or both for shortlist generation.

Test finalists with:

- `MegaDescriptor` only
- `MiewID` only
- dual-global late fusion where feasible
- existing Salamander multiview options where appropriate

Promotion rule:

- If local-stack winner changes when retrieval changes, shortlist quality is the real bottleneck and should be optimized before adding more local channels.

### Phase 7: Final Species-Specialized Confirmation

Goal: produce the best reviewed full submission recipe, not only the best local matcher in isolation.

Steps:

1. Freeze best reviewed stack per labeled species.
2. Run 5-fold confirmation on each species-finalist stack.
3. Build the combined species-specialized submission config.
4. For TexasHornedLizards, choose the least risky retrieval-local stack using transfer priors plus minimal public-LB sanity checks.

## What To Run First

Immediate order of execution:

1. Finish the already-running Salamander ALIKED operating-point work.
2. Materialize a cross-species pair-benchmark bakeoff with all fast wildlife-tools and Kornia channels.
3. Run SeaTurtle single-channel ARI discovery because that species has the largest unresolved local-matching upside.
4. Run Lynx single-channel ARI discovery on the Miew shortlist anchor.
5. Return to multi-channel fusion only after single-channel winners are stable on all labeled species.

## Most Likely Winners Right Now

These are priors, not conclusions:

- Salamander: `wt_aliked_lg` remains the strongest first bet because it already wins in reviewed workspace results.
- SeaTurtle: `wt_disk_lg` and `kornia_disk_adalam` are the first challengers I would test, because turtle imagery is outdoor, textured, and under-explored locally in this repo.
- Lynx: `wt_superpoint_lg`, `wt_aliked_lg`, and `kornia_keynet_adalam` are the most defensible first trio because Lynx identity signal is fine-grained flank texture with viewpoint change.
- Universal stack: unlikely to be truly optimal. Species-specialized winners are more plausible.

## Decision Rules

- Use pair-benchmark to prune, not to declare winners.
- Use mean CV ARI to promote species-level winners.
- Only update working knowledge from reviewed, artifact-backed CV results.
- Treat public LB as a late validation layer, mainly for Texas risk management and final tie-breaking.
- For direct comparability with older Salamander results, start weighted linear fusion on `clustering.method=agglo`, then expand to `components`, `hdbscan`, or `leiden` as follow-up backend tests.

## Repo-Local Follow-Through

- Backlog tracking: [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md)
- Current best-known facts: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)
- First-place paper walkthrough: [animalclef-2025-databoom-1st-place-walkthrough.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-databoom-1st-place-walkthrough.md)
