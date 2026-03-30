# Deep Research: Can Calibration Rescue Raw Match Counts?

**Date**: 2026-03-17
**Scope**: `users/evan/weighted-fusion-optimization`
**Primary Objective**: decide whether Salamander raw local match counts could beat `match_ratio` once `platt` or `isotonic` calibration is applied

## Executive Conclusion

- Yes, it is absolutely possible in principle that raw counts beat `match_ratio` **after** calibration, even though raw counts lost badly in the uncalibrated `cal-none` branch.
- The public WildFusion and wildlife-tools workflow is built around exactly that idea: raw similarity channels may live on incompatible scales, and calibration is used to map them into comparable probability-like scores before fusion.
- In this repo, the failed raw-count `cal-none` branch does **not** mean "raw counts are impossible." It means `matches + no normalization + no calibration` is not a viable Salamander route on the current `components` clustering setup.
- The strongest next test is not a full raw-count sweep. It is a narrow rescue experiment:
  - `wt_aliked_lg` raw-count + `platt`
  - then `wt_aliked_lg` raw-count + `isotonic`
  - then the same two runs for `wt_disk_lg` only if `ALIKED` does not rescue or if `DISK` remains close

## Why Calibration Could Rescue Raw Counts

### 1. The official WildFusion / wildlife-tools workflow expects calibration

wildlife-tools describes WildFusion as calibrated score fusion. Its official docs explicitly note that deep-feature similarities and local matching scores live on different scales and calibration is used to convert raw scores into probabilities before they are combined.

That means the raw-count hypothesis is not "use counts directly forever." It is "use raw counts as the channel input, then calibrate them onto a common probabilistic scale."

### 2. The repo's failed raw-count branch was uncalibrated by design

The failed branch pinned:

- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- `calibration.method=none`

That is a legitimate stress test, but it is also the hardest possible setting for raw counts. The local channel enters fusion without any rescaling, while the global branch already lives in a similarity-like range.

The result was a route-level collapse:

- `components_threshold=0.05`
- `pred_n_clusters=1`
- `ari_selected=0.0`

This is exactly the kind of score-scale failure calibration is meant to address.

### 3. Your repo's calibration implementation is capable of fixing score scale

The repo fits channel-specific calibrators in:

- `src/animalclef_pipeline/stages/calibrate_stage.py`
- `src/animalclef_pipeline/calibrate/pipeline.py`
- `src/animalclef_pipeline/calibrate/isotonic.py`
- `src/animalclef_pipeline/calibrate/platt.py`

Important behavior:

- with `calibration.method=none`, the raw branch bypasses calibration and injects raw scores directly into fusion
- with `calibration.method=platt` or `isotonic`, the local channel is first mapped to calibrated outputs through a monotonic regressor, then passed into fusion

That is why a rescue is plausible: the degenerate `cal-none` route and the calibrated route are not small variations of the same thing. They are materially different score pipelines.

## What The Official Sources Say

### wildlife-tools

Source:

- https://wildlifedatasets.github.io/wildlife-tools/sim_wildfusion/
- https://wildlifedatasets.github.io/wildlife-tools/inference/

Relevant guidance:

- local matching scores can range from `0` to infinity
- deep similarities and local scores are not naturally on the same scale
- calibration converts raw similarity scores into probabilities
- WildFusion then averages calibrated similarity pipelines

Interpretation for this repo:

- the official toolchain is fully consistent with the idea that raw counts can be useful **after** calibration
- the official docs do **not** support raw uncalibrated counts as the expected final form

### scikit-learn calibration guidance

Source:

- https://scikit-learn.org/stable/modules/calibration.html
- https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV

Relevant guidance:

- sigmoid calibration (`Platt`) is a logistic mapping and is generally more effective on smaller sample sizes
- isotonic calibration is more general and can correct any monotonic distortion
- isotonic is more prone to overfitting on small datasets and tends to be preferable when there are roughly `>1000` calibration samples
- isotonic can change ranking because it introduces ties; sigmoid preserves ranking because it is strictly monotonic

Interpretation for this repo:

- if raw counts are useful but badly scaled, both methods can in principle rescue them
- `platt` is the safer first test if calibration pair count is modest
- `isotonic` is the more powerful test if the raw-count distortion is not close to sigmoid-shaped and there are enough calibration pairs

## What Your Repo Already Tells Us

### Historical evidence

- `006-salamander-aliked-body-score-ablation` showed `match_ratio` beat raw counts on the earlier Salamander ALIKED branch
- the current best reviewed Salamander stack still uses `match_ratio`

This means ratio is the current default.

### New evidence

- the paper-faithful raw-count `cal-none` branch collapsed to one cluster for `ALIKED`, `DISK`, and `SIFT`
- the failure is channel-independent
- therefore the problem is likely score scale, not matcher quality

This is exactly the scenario where a calibration rescue is conceptually justified.

## Which Calibrator Is More Plausible Here?

### Platt / sigmoid

Reasons it may help:

- it is robust on smaller calibration sets
- it preserves score ranking
- it can compress extreme raw-count ranges into a usable probability interval

Reasons it may fail:

- if the raw-count distortion is not close to sigmoid-shaped, it may be too rigid

### Isotonic

Reasons it may help:

- it can correct arbitrary monotonic distortion, not just sigmoid-shaped distortion
- this is a strong match for raw counts if the scale problem is severe but ordering still contains signal

Reasons it may fail:

- it can overfit when calibration data is limited
- it introduces ties, which can slightly disturb ranking-driven behavior

## Best Current Inference

- Raw counts probably do still contain useful monotonic signal.
- Their uncalibrated scale is not compatible with the current fusion-plus-components pipeline.
- Therefore calibration could plausibly rescue raw counts.
- But the burden of proof is now on the calibrated raw-count branch, not on the ratio branch.

## Recommended Next Runs

1. `wt_aliked_lg` raw-count + `platt`
2. `wt_aliked_lg` raw-count + `isotonic`
3. Compare both directly against ratio-based `wt_aliked_lg` `cal-none=0.2917`
4. Only if one of those looks competitive, run:
   - `wt_disk_lg` raw-count + `platt`
   - `wt_disk_lg` raw-count + `isotonic`

## Bottom Line

- Yes, raw could beat ratio once calibrated.
- No, the current evidence does not show that yet.
- The failed raw-count `cal-none` branch actually strengthens the case for trying calibration, because it failed in the exact way calibration is designed to fix: incompatible score scale.
