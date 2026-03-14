# Heatmap Regression vs Optimal Transport Loss for Scale Detection

## Context

The current scale detector uses a UNet with Gaussian focal loss to regress a
heatmap, then extracts peaks post-hoc. This works (F1=0.653 on unseen images)
but requires manual threshold tuning per model. This document compares the
current approach to an optimal transport (OT) based loss, both using the same
UNet backbone.

## Current Approach: Gaussian Heatmap Regression

### How it works

1. **Target generation**: Place a 2D Gaussian (sigma=5px) at each annotated
   scale center → dense heatmap
2. **Loss**: Gaussian focal loss (CenterNet-style) — upweights peak locations,
   suppresses background with distance-based decay
3. **Inference**: sigmoid(logits) → `peak_local_max(min_distance, threshold_abs)`
   → detected scale centers

### Pros

- **Well-understood**: CenterNet, CornerNet, and most keypoint detectors use this
- **Simple implementation**: ~50 lines for target generation + loss
- **Dense supervision**: every pixel gets a gradient signal
- **Natural confidence**: peak height correlates with detection quality
- **Works with standard augmentation**: spatial transforms apply to both image
  and heatmap target (bilinear interpolation)
- **Proven on this problem**: F1=0.653 with 45 training tiles

### Cons

- **Sigma hyperparameter**: encodes assumed scale size — too small and the model
  can't resolve the peaks (below decoder spatial resolution), too large and nearby
  scales merge. Currently set to 5px based on ~1/4 median NN distance, but this
  is fragile.
- **Threshold sensitivity**: the sigmoid output range shifts across models, data
  sizes, and training epochs. Requires per-model threshold sweep (9 thresholds ×
  full inference = slow). F1 varies 0.1-0.3 across threshold choices.
- **Train/test mismatch**: training optimizes pixel-level heatmap reconstruction,
  but evaluation cares about detected point locations. Peak extraction is not part
  of the training loop — the model never sees its own detection errors.
- **Overlapping Gaussians**: when two scales are closer than ~2σ, their Gaussians
  merge into a single peak. The model literally cannot represent two close scales
  in the target. With σ=5 and scales ~12px apart, this is marginal.
- **Background pixel dominance**: even with focal loss, >99% of pixels are
  background. The loss is dominated by "correctly predicting zero" rather than
  "correctly finding peaks."
- **Radius regression coupling**: the second channel (radius) is trained with
  smooth L1 loss masked to peak regions, but peak regions are defined by the
  heatmap target — errors in one channel affect the other.

## Alternative: Optimal Transport Loss

### How it works

1. **Target**: raw point coordinates (no Gaussian rendering needed)
2. **Model output**: same UNet, same 2-channel output (heatmap + radius)
3. **Loss computation**:
   a. Normalize predicted heatmap to a probability distribution (spatial softmax)
   b. Represent GT points as an empirical distribution (uniform weight per point)
   c. Compute Sinkhorn divergence between predicted and GT distributions
   d. The loss penalizes the "earth-moving cost" to transform one distribution
      into the other
4. **Inference**: same peak extraction as before (but threshold matters less
   because the distribution is calibrated by construction)

### Sinkhorn divergence

The Sinkhorn divergence is a smoothed, differentiable approximation to the
Wasserstein (earth mover's) distance:

```
S_ε(P, Q) = OT_ε(P, Q) - 0.5 * OT_ε(P, P) - 0.5 * OT_ε(Q, Q)
```

where `OT_ε` is the entropy-regularized optimal transport cost. The
regularization parameter ε controls the smoothness (larger ε = smoother but
less precise). Available in the `geomloss` library as a single function call.

### Pros

- **No sigma hyperparameter**: the loss operates on point locations directly,
  not rendered Gaussians. Scale size doesn't need to be baked into the target.
- **Threshold-robust**: the predicted distribution's shape is what matters, not
  absolute values. A well-trained model produces sharp peaks at scale locations
  regardless of the sigmoid output range.
- **Geometric awareness**: OT respects spatial distance — a predicted peak 5px
  from the true location costs less than one 50px away. Gaussian focal loss
  treats these equally (both are "wrong pixel").
- **Handles close scales**: no Gaussian merging — the OT loss can distinguish
  two GT points 8px apart because it operates on point sets, not rendered maps.
- **Principled counting**: OT naturally penalizes both over- and under-detection.
  Too many predicted peaks → mass must be spread thin. Too few → mass must
  travel far. This is exactly the P/R tradeoff.
- **Differentiable end-to-end**: Sinkhorn iterations are fully differentiable
  (unlike Hungarian matching which requires a separate assignment step).

### Cons

- **Computational cost**: Sinkhorn iterations on a 256×256 grid with N GT points
  requires O(HW × N × K) where K is Sinkhorn iterations (~50-100). For 200 GT
  points on a 256×256 tile, this is ~800M operations per sample. May need to
  downsample the heatmap (e.g., 64×64) for the OT computation.
- **Memory**: the cost matrix between all predicted pixels and GT points can be
  large. For 256×256 (65K pixels) × 200 GT points = 13M entries × 4 bytes = 52MB
  per sample. Needs minibatch OT or spatial subsampling.
- **Regularization sensitivity**: ε too large → blurry solution (loss doesn't
  distinguish nearby peaks from merged peaks). ε too small → numerical instability
  and slow convergence. Requires tuning, though less sensitive than σ.
- **Less mature for detection**: OT losses are well-established in generative
  models (Wasserstein GAN) and point cloud matching, but less common in keypoint
  detection. Fewer reference implementations and best practices.
- **Unclear interaction with augmentation**: spatial augmentation changes the
  point set — need to transform GT points through the same augmentation pipeline,
  which is already handled for heatmaps via `additional_targets`.
- **Peak extraction still needed**: the model still outputs a heatmap — peak
  extraction is still a post-hoc step, just less threshold-sensitive.
- **New dependency**: `geomloss` library (or custom Sinkhorn implementation).

## Hybrid Approach: Gaussian Heatmap + OT Regularizer

A middle ground: keep Gaussian focal loss as the primary loss, add an OT term
as a regularizer.

```python
loss = focal_loss(pred_heatmap, gt_heatmap) + λ * sinkhorn_loss(pred_peaks, gt_points)
```

This requires extracting peaks during training (differentiable soft-argmax or
top-k), which adds complexity but gives the best of both worlds:
- Dense supervision from focal loss (stable gradients everywhere)
- Geometric point-matching from OT (calibrates peak locations)

## Practical Comparison

| Aspect | Gaussian Focal | Optimal Transport |
|--------|---------------|-------------------|
| Sigma hyperparameter | Yes (σ=5, sensitive) | No |
| Threshold sensitivity | High (F1 varies ±0.15) | Low |
| Close scale resolution | Limited by 2σ | Not limited |
| Computational cost | O(HW) per sample | O(HW × N × K) per sample |
| Memory | Low | High (cost matrix) |
| Implementation effort | Done (working) | ~100-200 lines + tuning |
| Library support | Native PyTorch | `geomloss` or custom |
| Augmentation compat | Built-in (albumentations) | Needs point transform |
| Maturity for detection | High (CenterNet etc.) | Low (novel application) |

## Review Notes

### Research perspective

**Missing literature context**: P2PNet (ICCV 2021) uses Hungarian matching for
crowd counting — the closest precedent for point detection with set-based losses.
DETR uses Hungarian matching for object detection. SuperGlue/LightGlue use
Sinkhorn optimal transport for keypoint matching. These should be referenced as
evidence that OT/matching-based losses work for spatial prediction tasks.

**"Geometric awareness" claim is overstated**: Gaussian focal loss does have
distance-weighted gradients through the `(1-target)^β` suppression term — pixels
near GT peaks get less negative gradient than distant pixels. It's not binary
"right/wrong pixel." The advantage of OT is more about *explicit* distance in the
loss value, not about having *any* spatial gradient.

**Root cause analysis needed**: What's actually causing F1=0.653? Candidates:
1. Threshold sensitivity (fixable with Platt scaling)
2. Sigma mismatch (scales vary in size)
3. Insufficient data (only 45 tiles)
4. Annotation noise (inconsistency between annotators/rounds)

We should test hypothesis #1 (Platt scaling) before investing in OT. If
calibration gets F1 to 0.75+, the threshold was the bottleneck and OT may be
unnecessary.

**Hybrid approach needs specificity**: "Differentiable soft-argmax" collapses
to a single point (the weighted mean) — doesn't work for multi-peak extraction.
Differentiable top-k is an active research area (e.g., perturbed optimizers).
A simpler alternative: add a **count loss** as regularization:
`|sum(sigmoid(heatmap)) - N_gt|`. This penalizes over/under-detection and
indirectly calibrates the threshold, without requiring peak extraction during
training.

### Engineering perspective

**Memory estimates are too pessimistic**: `geomloss` uses online Sinkhorn with
KeOps backend — it never materializes the full cost matrix. Actual memory is
O(HW + N), not O(HW × N). The computational cost concern is also overstated
for our tile sizes (256×256 with ~50-200 GT points).

**Augmentation is a non-issue**: Albumentations natively supports `keypoint`
type targets, which transform point coordinates through spatial augmentations.
This is ~5 lines of config change — not a blocker.

**Platt scaling details needed**: Must specify:
- Calibration data: held-out tiles from training set (e.g., 20% split)
- What to calibrate: map peak heights → P(true positive) using logistic regression
- Where applied: post-sigmoid, before `threshold_abs` in predict pipeline
- Per-tile vs per-image: calibrate on per-peak level, apply uniformly

**Radius channel interaction with OT**: The current radius regression is masked
to heatmap peaks (`heatmap > 0.5`). With OT loss, there are no explicit peaks
in the target — need an alternative masking strategy. Options:
- Mask to top-k predicted peaks (by sigmoid value)
- Mask to σ-radius disks around GT points (independent of heatmap target)
- Drop the radius channel entirely (estimate radius from NN distance post-hoc,
  which is what `_estimate_radii` already does)

**Benchmark needed**: The computational cost comparison ("~800M operations") is
abstract. A 5-minute benchmark of `geomloss.SamplesLoss` on a 64×64 grid with
100 points would give a concrete wall-clock comparison vs Gaussian focal loss.

## Recommendation

**Short term**: Add Platt calibration to the current Gaussian focal loss pipeline.
This fixes the threshold sensitivity problem (~20 lines, no retraining needed)
and is the fastest path to better pre-annotations.

**Medium term**: If F1 plateaus below ~0.8 despite more annotations, try the OT
loss. The most likely gains are from:
1. Eliminating sigma — scales vary in size across the belly (center vs edges)
2. Better close-scale resolution — some regions have tightly packed scales
3. Geometric gradients — the model gets "warmer/colder" signal for near-miss peaks

**Implementation plan for OT** (if pursued):
1. Start with `geomloss.SamplesLoss("sinkhorn", blur=5.0)` on downsampled
   heatmap (64×64) to manage memory
2. Compare against Gaussian focal loss on same data split
3. If OT wins, try the hybrid loss
4. Keep the UNet architecture unchanged throughout
