# Deep Research: Modernizing `local.count_thresholds`

**Date**: 2026-03-18
**Scope**: `users/evan/weighted-fusion-optimization`
**Primary Objective**: improve the repo's current hard count-threshold treatment for local matching with stronger, modern, ARI-oriented methods

## Executive Conclusions

- The current repo behavior is much simpler than the codebase actually allows. The implementation already supports multi-threshold wildlife-tools outputs as separate local channels that can be calibrated and fused independently, but most active experiment configs still collapse `local.count_thresholds` to `[0.3]`.
- The strongest immediate upgrade is not exotic: stop treating count threshold as a single magic scalar and instead turn it into a calibrated feature family. That is the clearest overlap between current code support, wildlife-tools documentation, WildFusion, and prior AnimalCLEF winners.
- The strongest next code upgrade is to replace hard thresholded counts with confidence-weighted or curve-based local evidence. The 2025 DataBoom winner did not rely on a bare match count; they used a local similarity built from the affinities of mutual-nearest-neighbor correspondences.
- Calibration should be treated as part of threshold design, not as cleanup after threshold design. WildFusion, wildlife-tools, and the 2025 webmaking system all support that framing.
- If you want the single best long-run direction, it is this: richer count-derived features -> per-channel calibration -> learned or weighted fusion, with species-specific selection.

## What The Repo Is Doing Today

### Code support

- `src/animalclef_pipeline/match/lightglue.py` builds `CollectCounts(thresholds=...)`.
- `src/animalclef_pipeline/match/features.py` already expands multi-threshold outputs into separate channels such as `t0.2`, `t0.3`, and `t0.5`.
- `src/animalclef_pipeline/stages/local_match_stage.py` and `src/animalclef_pipeline/stages/fuse_stage.py` can calibrate and fuse those channels independently.

### Config usage

- The config schema default is still `count_thresholds: [0.3, 0.5, 0.7]`.
- In practice, the current workspace has standardized almost everything onto `[0.3]`.
- Local grep on 2026-03-18 found `84` checked-in experiment configs using `count_thresholds: [0.3]`.

Implication:

- The current search has mostly been "pick one threshold" rather than "learn how count evidence behaves across thresholds."

## What The External Sources Actually Support

| Source | Relevant claim | Consequence for this repo |
|---|---|---|
| wildlife-tools docs | local matching scores and global similarities live on different scales; calibration converts raw scores into same-ID probabilities; WildFusion averages calibrated pipelines | count thresholds should feed calibrated channels, not be treated as final scores |
| wildlife-tools baseline docs | `CollectCounts` can count significant matches at several thresholds such as `0.25`, `0.5`, and `0.75` | multi-threshold local evidence is an intended workflow, not a hack |
| LightGlue README | `filter_threshold` controls match confidence; higher values give fewer but stronger matches; depth/width adaptivity changes match supply | upstream matcher thresholds and pruning materially affect downstream count distributions |
| ALIKED README | detector supports `top_k`, detector score threshold, `n_limit`, and rotation-aware model variants | local count threshold quality depends on upstream keypoint supply and detector policy |
| LoFTR paper/site | coarse matches are selected by confidence threshold plus mutual-nearest-neighbor consistency | thresholding is already part of the detector-free matcher design; a single downstream count cut is only one layer of the decision stack |
| WildFusion paper | calibrated fusion of global and local similarities is the key design prior | count-threshold tuning without calibration/fusion is too weak a framing |
| AnimalCLEF 2025 DataBoom 1st place | local similarity was built from mutual-nearest-neighbor matches and the mean affinity over those matches | confidence-weighted or soft local evidence is a better public prior than bare threshold counts |
| AnimalCLEF 2025 webmaking 2nd place | major gain came from WildFusion; later stages added XGBoost over heterogeneous features | learned fusion over count-derived features is justified once the feature surface is credible |
| calibration references | sigmoid is stable but rigid; isotonic is flexible but data-hungry; beta handles skewed score shapes better than plain logistic; regularized isotonic can control overfit | count-threshold modernization should include calibrator choice, not just threshold choice |

## Best Upgrade Paths, Ranked

### 1. Multi-threshold channels plus calibration and fusion

This is the best immediate path because it is mostly supported already.

Why it is strong:

- wildlife-tools explicitly supports multiple count thresholds.
- your code already expands multi-threshold outputs into separate channels
- the current fusion stack can already optimize weights or learn a pairwise model over multiple local channels

Recommended threshold ladder:

- conservative first pass: `[0.15, 0.25, 0.35, 0.50, 0.70]`
- if compute must stay tighter: `[0.20, 0.30, 0.45, 0.60]`

How to use it:

- keep each threshold as its own channel
- calibrate each threshold channel separately
- let `fusion.method=linear`, `logistic`, or `xgboost` decide which thresholds matter

Why this is better than a single threshold:

- low thresholds capture recall-heavy evidence
- high thresholds capture precision-heavy evidence
- fusion can learn a useful mix instead of forcing one operating point to serve every pair

This is the highest-confidence recommendation.

### 2. Replace hard counts with confidence-weighted soft counts

This is the best next code change.

Public support:

- DataBoom's 2025 winner used the average affinity of accepted matches, not a single hard count.
- LightGlue and LoFTR both expose match confidence as a meaningful signal.

Concrete feature ideas:

- sum of match confidences
- mean confidence of accepted matches
- top-k mean confidence
- confidence histogram bins
- area under the threshold-count curve

Why it should help:

- a pair with `20` weak matches should not necessarily equal a pair with `20` very strong matches
- hard thresholds throw away ordering information that modern matchers already produce

This is the highest-upside recommendation that requires code.

### 3. Add richer count-derived features, not just one count

The repo already uses `match_ratio` in some branches, and the research supports going further.

Strong candidates:

- raw count
- match ratio
- inlier count
- inlier ratio
- threshold-curve slope between low and high confidence bins
- confidence-weighted count divided by keypoint supply

Why this matters:

- count alone is confounded by keypoint budget, image scale, and detector aggressiveness
- ratio alone can hide useful absolute evidence
- inlier features often separate "many but sloppy" from "few but geometrically consistent"

This is a better target feature set for learned fusion than any single score mode.

### 4. Treat calibrator choice as part of threshold design

This is the main lesson from the calibration literature.

Recommended policy:

- Salamander, Lynx: start with `platt`; add beta-style calibration if implemented
- SeaTurtle: compare `platt` and `isotonic`; consider ROC-regularized isotonic later
- Texas: avoid supervised threshold selection unless you have a trustworthy transfer or public-LB protocol

Why this matters:

- skewed count distributions are exactly where plain logistic calibration can be too rigid
- small calibration sets are exactly where isotonic can become unstable

This is a medium-cost code/data improvement with high conceptual payoff.

### 5. Use a learned pairwise model over threshold features and global context

Public support:

- webmaking used XGBoost over global embeddings, neighbor features, and metadata after WildFusion
- Tim Riggins used a gradient-boosted pairwise classifier over pretrained similarities and local counts

Feature bundle to try:

- global similarity
- threshold channels
- soft-count features
- match ratio
- inlier ratio
- missing-feature indicators
- optional metadata such as orientation or dataset

Best models:

- first: logistic regression
- second: XGBoost

Why this helps:

- different thresholds are not independent
- a learned model can capture interactions like "high global sim plus modest high-confidence local evidence" or "low global sim but extremely strong local geometry"

### 6. Expose upstream matcher controls before over-optimizing downstream counts

Count threshold quality depends on how the matcher and detector generate candidates.

Highest-value controls:

- LightGlue: `filter_threshold`, `depth_confidence`, `width_confidence`
- ALIKED: `top_k`, detector score threshold, model variant, especially `aliked-n16rot`
- LoFTR: coarse confidence threshold if that path gets a richer config surface

Why this matters:

- if the matcher is too permissive, your downstream count threshold is cleaning up an avoidable mess
- if the detector is too sparse, threshold sweeps may look artificially brittle because there is not enough evidence to begin with

### 7. Make threshold policy species-specific and matcher-specific

The 2025 systems were species-adaptive, and the datasets here are clearly heterogeneous.

Practical implication:

- Salamander should tolerate lower support and prefer stabler calibration
- SeaTurtle can support richer calibration and possibly higher-confidence thresholds
- Lynx likely benefits from orientation-robust or crop-stabilized local evidence

Do not assume the same threshold ladder or calibrator should win everywhere.

## What I Would Not Do

- Do not keep spending time on single-threshold `[0.3]` versus `[0.35]` style sweeps as if that is the main decision surface.
- Do not compare raw count thresholds without calibration if the intended downstream use is multi-channel fusion.
- Do not infer a threshold conclusion from one matcher family and carry it over to another matcher family.
- Do not trust isotonic everywhere just because it is flexible; on sparse species it can be the wrong bias.

## Best Practical Experiment Program

### Stage 0: zero-code config-only upgrade

Target:

- existing strong wildlife-tools configs, especially Salamander and Lynx finalists

Sweep:

- `local.count_thresholds` as a multi-threshold ladder
- `calibration.method = platt, isotonic`
- `fusion.method = linear` first, `logistic` second

Capture:

- ARI first
- ECE and Brier for each threshold channel
- learned weights over threshold channels
- cluster profile and giant-component risk

Decision rule:

- keep the multi-threshold route only if mean ARI beats the single-threshold control or matches within `0.005` while improving calibration or cluster safety

### Stage 1: soft-count feature upgrade

Code additions:

- confidence-weighted sum
- confidence histogram bins
- threshold-curve AUC
- optional inlier count and inlier ratio where geometry is available

Models:

- `platt`, `isotonic`
- `logistic` or `xgboost` pairwise fusion on top

Decision rule:

- promote only if soft-count features beat the best hard-threshold family on grouped CV

### Stage 2: calibrator expansion

Code additions:

- beta calibration
- temperature scaling
- optionally ROC-regularized isotonic if standard isotonic shows signal but instability

Decision rule:

- treat calibrator family as a per-species, per-feature choice

## Highest-Value Next Steps For This Repo

1. Run a config-only multi-threshold experiment on the current strongest wildlife-tools branches instead of another `[0.3]`-only control.
2. Materialize a code task for confidence-weighted soft counts.
3. Add beta calibration before spending more budget on tiny single-threshold sweeps.
4. Add inlier-based local features where the backend can provide them cheaply.
5. Only after that, decide whether logistic or XGBoost pairwise fusion is worth the extra variance.

## Bottom Line

- The best way to improve `local.count_thresholds` is to stop treating it as one threshold.
- The strongest low-risk upgrade is multi-threshold calibrated fusion.
- The strongest medium-risk upgrade is confidence-weighted soft local evidence.
- The strongest long-run upgrade is a learned pairwise model over calibrated threshold-curve and geometry-aware local features.
