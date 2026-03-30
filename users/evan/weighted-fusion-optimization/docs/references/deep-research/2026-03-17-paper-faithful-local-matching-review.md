# Deep Research: Paper-Faithful Salamander Local Matching Review

**Date**: 2026-03-17
**Scope**: `users/evan/weighted-fusion-optimization`
**Primary Objective**: decide whether Salamander local matching should stay on the repo's current `match_ratio` branch or also be tested on a more paper-faithful raw-count branch

## Executive Conclusion

- Historical Salamander evidence inside this repo favors `match_ratio`, not raw match counts. The clearest direct evidence is `006-salamander-aliked-body-score-ablation`, where `raw-ratio=0.1923` beat `raw-count=0.1870` and `body-ratio=0.1896` beat `body-count=0.1870`.
- The public winner-style priors are still closer to raw counts plus calibration than to the repo's current ratio-normalized branch. DataBoom, webmaking, WildFusion, and wildlife-tools all describe local match evidence in a way that is more naturally aligned with raw counts followed by calibration or weighted fusion.
- Those two statements are not contradictory. The current repo evidence says raw counts are weak when used naively on Salamander ALIKED. The public papers suggest raw counts can become competitive once calibration and multi-channel weighting are allowed to rescale them.
- The correct next step is not to replace `match_ratio`. It is to run a separate paper-faithful branch that pins:
  - `local.match_score_mode=matches`
  - `fusion.uncalibrated_local_normalization=none`
  - the same raw-A0 `k300_b300` shortlist base
  - one wildlife-tools channel per run
  - `none`, `platt`, and `isotonic` calibration

## Historical Repo Evidence

### What has already been shown locally

| Experiment | Compared score modes | Result | Practical lesson |
|---|---|---|---|
| `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation` | `raw-count`, `raw-ratio`, `body-count`, `body-ratio` | `raw-ratio=0.1923` > `raw-count=0.1870`; `body-ratio=0.1896` > `body-count=0.1870` | raw counts are not the Salamander default on the existing ALIKED branch |
| `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search` | non-TTA square-pad branches | body `match_ratio` line became the reviewed non-TTA winner | ratio-based scoring stayed promotable on stronger preprocessing too |
| `experiments/05-local-matching/001-salamander-aliked-operating-point` | stronger ALIKED operating points on top of `008` | current best-reviewed Salamander config still uses `match_ratio` | the strongest validated staged-package result remains ratio-based |

### What has **not** been shown locally yet

- No clean Salamander study in this repo has tested raw counts together with the full public-paper-style calibration ladder on the raw-A0 local branch.
- No clean Salamander study in this repo has tested whether raw counts become stronger once uncalibrated local rank normalization is removed.
- No clean Salamander study in this repo has yet compared paper-faithful raw-count single-channel winners against later weighted multi-channel fusion under ARI.

## What The Public Sources Actually Say

### DataBoom 1st place

Source: https://ceur-ws.org/Vol-4038/paper_251.pdf

- Their winning structure is shortlist first, multiple local branches second, weighted aggregation third, novelty handling last.
- The shortlist operating point in the public ablation ladder is `B=50`, which is a useful prior but not a mandatory default for this repo's ARI objective.
- Their described gain ladder moves from better global retrieval to local matching to segmentation to optimized fusion weights.
- Their fusion-weight optimization uses Powell-style optimization, which is structurally close to this repo's `powell_linear` path.

Why it matters here:

- DataBoom is the strongest public argument that "local scores should first be treated as weighted evidence channels" rather than only as ratio-normalized corrections to a global matrix.

### webmaking 2nd place

Source: https://ceur-ws.org/Vol-4038/paper_253.pdf

- Their WildFusion stage used five local branches:
  - `SuperPoint-LG`
  - `ALIKE-LG`
  - `DISK-LG`
  - `SIFT-LG`
  - `LoFTR`
- Their public gain ladder shows the biggest jump came from adding WildFusion before the later XGBoost and species-specific stages.
- Their broader stack used isotonic calibration and later learned fusion, not just raw equal averaging of uncalibrated local scores.

Why it matters here:

- This is the strongest public prior for running all wildlife-tools single-channel challengers first, then checking calibration, then only later checking learned or weighted fusion.
- It also means the current repo's `wt_aliked_lg` branch should be treated as an `ALIKE-LG` approximation, not a perfect reproduction, because the repo exposes `ALIKED`.

### Tim Riggins 7th place

Source: https://ceur-ws.org/Vol-4038/paper_249.pdf

- Their public note supports the idea that pretrained global features plus local match-derived features can become stronger through a learned pairwise model.

Why it matters here:

- This justifies later `logistic` or `xgboost` pairwise fusion work, but only after the simpler single-channel and calibration comparisons are clear.

### already mygo 34th place

Source: https://ceur-ws.org/Vol-4038/paper_252.pdf

- Their note keeps `ALIKED` and `DISK` credible as local challengers in a multi-level fusion system.

Why it matters here:

- This supports keeping `wt_disk_lg` in the Phase B comparison set rather than assuming ALIKED should be the only serious local channel.

### dongyeonkim10 44th place

Source: https://ceur-ws.org/Vol-4038/paper_245.pdf

- Their public note is most useful for Salamander-specific orientation normalization and TTA.

Why it matters here:

- It does not change the paper-faithful score-mode decision directly, but it reinforces that Salamander work can justify species-specific branches after the core matcher/calibration question is settled.

## Documentation Review

### wildlife-tools / WildFusion docs

Sources:

- https://wildlifedatasets.github.io/wildlife-tools/examples/similarity/
- https://wildlifedatasets.github.io/wildlife-tools/examples/similarity/#wildfusion
- https://github.com/WildlifeDatasets/wildlife-tools

Key points:

- wildlife-tools' own WildFusion examples center local similarity channels, `CollectCounts`, and calibrated similarity fusion.
- The public docs expose calibration as a first-class part of the intended workflow, not a post-hoc cleanup step.
- The examples are much closer in spirit to raw local evidence plus calibration than to the repo's current Salamander `match_ratio + rank-normalized equal_average` path.

### LightGlue docs

Sources:

- https://github.com/cvg/LightGlue
- https://arxiv.org/abs/2306.13643

Key points:

- LightGlue officially supports `SuperPoint`, `DISK`, `ALIKED`, and `SIFT`.
- Higher keypoint budgets can help, but runtime/throughput behavior changes materially with keypoint count and hardware.
- This supports the repo's current operating-point tuning work, but it does not itself argue for ratio scoring over raw counts.

### Kornia docs

Sources:

- https://kornia.readthedocs.io/en/stable/feature.html
- https://github.com/kornia/kornia/blob/v0.8.2/kornia/feature/integrated.py

Key points:

- `DISK + LightGlue` is an officially supported Kornia feature family.
- `LoFTR` is detector-free and returns correspondences/confidence rather than stable per-image detector feature counts.

Why it matters here:

- This supports `kornia_disk_lg` as the clean first Kornia-LightGlue extension.
- It also supports the repo's LoFTR handling change: detector-style feature-count normalization is not naturally defined for LoFTR.

## What This Means For The Current Repo

### Current ratio branch

The current Salamander local default remains justified because:

- it is the stronger historical choice inside this repo
- it produced the current best-reviewed staged-package Salamander result
- it is the right causal control for "what has already worked here"

### New paper-faithful branch

The new comparison branch is also justified because:

- it is much closer to how the public winner-style systems describe local evidence
- it isolates the exact question the historical repo experiments did **not** answer
- it lets calibration do the rescaling work instead of front-loading that decision into `match_ratio`

The repo now supports that comparison through:

- `experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder`
- `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/scripts/materialize_wildfusion_ladder_configs.py`
- `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch`

Pinned paper-faithful differences:

- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- same `k300_b300` raw-A0 base
- same wildlife-tools single-channel ladder

## Decision Rule

- Do **not** replace the current ratio-based Salamander default before the new branch has real ARI evidence.
- Do run the raw-count paper-faithful ladder because the public winner/documentation prior is strong enough that skipping it would leave an important question unresolved.
- Judge the branch on `ari_selected`, not on whether it more closely resembles a paper.

## Recommended Next Runs

1. Finish the current ratio-based `cal-none` Phase B batch already in flight.
2. Run the paper-faithful `cal-none` wildlife-tools batch from:
   - `experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/submit_wildlife_paper_faithful.sbatch`
3. Compare ratio versus raw-count single-channel ARI before broadening calibration.
4. Only then run `platt` and `isotonic` on the channels that remain competitive.
5. Reserve weighted multi-channel fusion for the finalists.

## Bottom Line

- Current best local evidence inside this repo says `match_ratio` has worked better than raw counts for Salamander.
- Current best public winner/doc prior says raw local evidence plus calibration is still important enough to test rigorously.
- The correct answer is to keep both branches alive long enough to compare them directly under the same Salamander A0 `k300_b300` protocol.
