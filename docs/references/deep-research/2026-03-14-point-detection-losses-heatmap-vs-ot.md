# Reference: Point Detection Losses — Heatmap Regression vs Optimal Transport

**Source**: Literature survey (multiple papers)
**Date Captured**: 2026-03-14
**Type**: deep-research

## Summary

A comprehensive comparison of loss functions for dense point detection from point
annotations, covering Gaussian heatmap regression, optimal transport (OT) losses,
and Hungarian matching. Motivated by scale detection in horned lizard images, where
the current Gaussian focal loss requires per-model threshold tuning.

## Key Points

- **DM-Count (NeurIPS 2020)** proves OT loss has tighter generalization bounds than Gaussian-smoothed density maps
- **P2PNet (ICCV 2021)** eliminates density maps entirely via set prediction with Hungarian matching
- **Generalized Loss (CVPR 2021)** shows pixel-wise L2 and Bayesian loss are suboptimal special cases of unbalanced OT
- CenterNet-style sigma is object-size-adaptive, not fixed — our fixed sigma=5 may be suboptimal
- GeomLoss library achieves 1000x speedup over naive Sinkhorn with linear memory via KeOps

## Literature Review

### 1. Gaussian Heatmap Regression (CenterNet family)

**Papers**: Objects as Points (Zhou et al., 2019), CornerNet (Law & Deng, 2018)

**How it works**: Place a Gaussian kernel at each GT point, train a network to
regress this heatmap. At inference, extract local maxima above a threshold.

**CenterNet's sigma selection**: Unlike our fixed sigma=5, CenterNet computes
sigma adaptively based on object bounding box size. The radius is chosen such
that any pair of corner points within the radius generates a box with IoU ≥ t
with ground truth. This is more principled than our approach of setting sigma
to 1/4 of median nearest-neighbor distance.

**Gaussian focal loss**: The penalty function is:
- Positive (at peaks): `-(1-p)^α * log(p)` — standard focal loss
- Negative (away from peaks): `-(1-Y)^β * p^α * log(1-p)` — suppressed by
  distance to nearest peak via the Gaussian target Y

The `(1-Y)^β` term provides implicit geometric awareness — pixels near peaks
get less negative gradient. However, this is a coarse approximation: the gradient
depends on the rendered Gaussian target, not on the actual spatial distance to
the nearest GT point.

**Limitations for dense point detection**:
- Sigma must encode expected object/point size a priori
- Overlapping Gaussians merge nearby points (separation limit ~2σ)
- Background pixels dominate the loss despite focal weighting
- Peak extraction is post-hoc — training doesn't optimize for detection quality

**Relevance to our problem**: Lizard scales are quasi-regular with ~12px spacing
at target_width=1500. With σ=5, the Gaussian FWHM is ~12px, meaning adjacent
scale Gaussians are barely resolvable. This may explain some missed detections.

### 2. DM-Count: Distribution Matching via Optimal Transport (NeurIPS 2020)

**Paper**: Wang & Liu et al., "Distribution Matching for Crowd Counting"
**Code**: https://github.com/cvlab-stonybrook/DM-Count

**Key insight**: Instead of smoothing GT point annotations with Gaussians to
create a density map target (which introduces a hyperparameter and loses
information), treat both the predicted density map and GT points as probability
distributions and minimize their optimal transport distance.

**Loss formulation** (three components):
1. **Counting loss**: `|sum(predicted) - N_gt|` — ensures correct total count
2. **OT loss**: Sinkhorn divergence between normalized predicted density and
   normalized GT point distribution — ensures spatial accuracy
3. **Total Variation loss**: `sum(|∇predicted|)` — stabilizes OT computation
   by encouraging smooth predictions

**Implementation details** (from `losses/ot_loss.py`):
- Cost matrix: squared Euclidean distance between pixel coordinates and GT points
- Sinkhorn iterations: ~100, with log-domain stabilization
- Normalization: both distributions normalized to sum to 1
- The OT is computed on downsampled feature maps (not full resolution)

**Theoretical result**: The generalization error bound of OT-based density
matching is O(1/√n) where n is the number of training samples, which is tighter
than the Gaussian-smoothed MSE bound. This means OT losses provably generalize
better with limited training data.

**Results**: State-of-the-art MAE on UCF-QNRF, NWPU-Crowd, ShanghaiTech,
UCF-CC50. Outperforms Gaussian-smoothed baselines by 12-15% in MAE.

**Relevance to our problem**: DM-Count's architecture is a standard CNN
backbone + density head — very similar to our UNet. The loss swap is nearly
drop-in. The counting loss component would directly address our threshold
sensitivity problem (calibrates the overall scale of predictions).

### 3. P2PNet: Point-to-Point Prediction (ICCV 2021)

**Paper**: Song et al., "Rethinking Counting and Localization in Crowds:
A Purely Point-Based Framework"
**Code**: https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet

**Key insight**: Instead of predicting a density map and extracting peaks,
directly predict a set of 2D point coordinates. Use Hungarian matching to
assign predicted points to GT points during training.

**Architecture**:
- Backbone: VGG16 or similar CNN
- Head: predicts N fixed "point proposals" (like DETR's object queries)
- Each proposal: (x, y, confidence)
- Hungarian matching assigns proposals to GT points for loss computation

**Loss function**:
- Matched pairs: L1 distance between predicted and GT point coordinates
- Unmatched predictions: penalized via confidence loss (should predict low confidence)
- Unmatched GT: penalized as false negatives

**How threshold sensitivity is handled**: Each predicted point has an explicit
confidence score trained with binary cross-entropy against matched/unmatched
labels. The confidence is directly supervised (not derived from heatmap peak
height), so it's naturally calibrated.

**Results**: 12.4% MAE reduction over DM-Count on crowd counting benchmarks.
Best localization accuracy (nAP metric).

**Limitations**:
- Requires fixed maximum number of proposals N — must be >> expected count
- Hungarian matching is O(N³) per sample — expensive for large N
- Architecture is more complex than simple UNet + density head
- Doesn't trivially integrate with our existing pipeline

**Relevance to our problem**: P2PNet is the most principled solution to our
threshold problem (explicit confidence per point), but requires significant
architecture changes. The Hungarian matching cost may be acceptable for our
scale counts (~100-300 per tile crop).

### 4. Generalized Loss via Unbalanced Optimal Transport (CVPR 2021)

**Paper**: Wan et al., "A Generalized Loss Function for Crowd Counting and
Localization"
**Code**: https://github.com/jia-wan/GeneralizedLoss-Counting-Pytorch

**Key insight**: Unifies pixel-wise losses and OT losses into a single
framework. Shows that L2 loss (MSE) and Bayesian loss are special cases of
the generalized OT formulation — and suboptimal ones.

**Formulation**: Uses unbalanced OT (allows mass creation/destruction) rather
than balanced OT (DM-Count). This is important because:
- Balanced OT forces predicted density to integrate to exactly N_gt
- Unbalanced OT allows the model to learn the count as part of optimization
- A perspective-guided transport cost handles scale variation in crowd images

**Results**: Best localization performance on NWPU-Crowd and UCF-QNRF.
Outperforms DM-Count on localization metrics.

**Relevance to our problem**: The unbalanced formulation is attractive because
our model should learn to suppress predictions outside the belly region
(create/destroy mass freely). The perspective-guided cost could be adapted
to handle our scale size variation across the belly (center vs edges).

### 5. Cell Counting and Detection with Point Annotations

**Papers**:
- CellRegNet (2024): CNN/Transformer hybrid for cell detection via density maps
- Adaptive Focal Inverse Distance Transform Maps (2023): alternative to Gaussians
- End-to-End Cell Recognition by Point Annotation (MICCAI 2022)

**Common approaches in biological counting**:
1. **Density map regression** (most common): UNet/FCN predicts density, integrate
   for count. Uses Gaussian kernels at annotations. Same limitations as CenterNet.
2. **Detection-based**: predict bounding boxes or instance masks, count instances.
   Requires more annotation than points.
3. **Point prediction**: P2PNet-style direct point regression. Emerging approach.

**Key finding from surveys (2024-2025)**: Density-based methods still outperform
detection-based methods for total count estimation. Point prediction methods
excel at localization but gap remains for counting accuracy.

**Relevance**: Our scale detection is essentially cell/blob counting in a
quasi-regular lattice. The biological counting literature confirms that density
map regression with point annotations is the standard approach, with OT losses
being the current state-of-the-art improvement.

### 6. Computational Practicality of OT Losses

**GeomLoss library** (https://www.kernel-operations.io/geomloss/):
- Uses KeOps for GPU-accelerated map-reduce operations
- **Linear memory** (not quadratic) — never materializes full cost matrix
- 50-100x faster than standard Sinkhorn on typical 3D problems
- 1000x+ speedup on large-scale shape analysis tasks
- Three backends: tensorized (small), online (medium), multiscale (large)
- Log-domain stabilization eliminates numeric overflow for small ε
- Supports automatic differentiation for backpropagation

**Practical cost estimate for our problem**:
- Tile: 256×256 = 65K pixels, ~50-200 GT points
- With online backend: O(65K + 200) memory, not O(65K × 200)
- Expected overhead: ~2-5x slower than Gaussian focal loss per batch
- Feasible for training, not a blocker

**DM-Count's approach**: Computes OT on downsampled feature maps (~64×64 or
32×32), not full resolution. This reduces cost to O(4K × 200) ≈ 800K entries,
very manageable.

### 7. Calibration Approaches (Alternative to OT)

**Platt scaling / Temperature scaling**:
- Fit a single temperature T on held-out data: `calibrated = sigmoid(logit / T)`
- Standard in classification, less explored for dense prediction
- For heatmaps: collect peak heights and match/no-match labels, fit logistic
  regression on held-out tiles
- Advantages: no retraining, ~20 lines of code, fixes threshold problem
- Limitations: doesn't fix fundamental issues (sigma, Gaussian merging)

**Count regularization** (simpler alternative):
- Add `λ * |sum(sigmoid(heatmap)) - N_gt|` to the loss
- Forces the model to predict the right number of peaks
- Implicitly calibrates the sigmoid output range
- Used as a component in DM-Count

## Comparison Matrix

| Method | Sigma-free | Threshold-robust | Close points | Memory | Impl. effort | Evidence |
|--------|-----------|-----------------|-------------|--------|-------------|----------|
| Gaussian focal (current) | No | No | Limited (2σ) | Low | Done | F1=0.653 |
| + Platt calibration | No | Yes | Limited (2σ) | Low | ~20 lines | Theory |
| + Count loss | No | Partial | Limited (2σ) | Low | ~10 lines | DM-Count |
| DM-Count (OT loss) | **Yes** | **Yes** | Better | Medium | ~100 lines | SOTA crowd counting |
| Generalized (unbalanced OT) | **Yes** | **Yes** | **Best** | Medium | ~150 lines | CVPR 2021 |
| P2PNet (Hungarian) | **Yes** | **Yes** | **Best** | High | ~300+ lines | ICCV 2021 Oral |

## Recommendations for Scale Detection

### Incremental path (recommended):

1. **Now**: Add count loss regularization to current Gaussian focal loss:
   `loss = focal + 0.1 * |sum(sigmoid(heatmap)) - N_gt|`
   This is 10 lines of code and partially addresses calibration.

2. **Next**: Replace Gaussian focal loss with DM-Count's OT formulation.
   Keep UNet architecture, change only the loss function. Use their three-term
   loss (counting + OT + TV). Eliminates sigma hyperparameter entirely.

3. **If needed**: Switch to P2PNet-style set prediction for explicit per-point
   confidence. Only if OT loss doesn't reach target F1.

### Why DM-Count over P2PNet for our problem:

- Our UNet architecture stays unchanged — only the loss changes
- DM-Count has a simpler implementation (~100 lines vs 300+)
- Our point counts per tile (50-200) are manageable for Sinkhorn
- DM-Count has theoretical generalization guarantees
- DM-Count's counting loss directly solves our threshold problem
- P2PNet requires fixed proposal count N >> expected count, and O(N³) matching

## Connections

- **Related concepts**: `docs/concepts/strategy-horned-lizard-reid.md`
- **Informs experiments**: `users/anthony/experiments/006-horned-lizard-scales/docs/heatmap-vs-optimal-transport.md`

## Sources

- [DM-Count: Distribution Matching for Crowd Counting (NeurIPS 2020)](https://arxiv.org/abs/2009.13077)
- [P2PNet: Rethinking Counting and Localization in Crowds (ICCV 2021)](https://arxiv.org/abs/2107.12746)
- [Generalized Loss Function for Crowd Counting (CVPR 2021)](https://openaccess.thecvf.com/content/CVPR2021/html/Wan_A_Generalized_Loss_Function_for_Crowd_Counting_and_Localization_CVPR_2021_paper.html)
- [CellRegNet: Point Annotation-Based Cell Detection (2024)](https://www.mdpi.com/2306-5354/11/8/814)
- [OT for Microscopic Cell Counting (2023)](https://link.springer.com/article/10.1007/s11517-023-02862-7)
- [GeomLoss: Geometric Loss Functions](https://www.kernel-operations.io/geomloss/)
- [DM-Count OT Loss Implementation](https://github.com/cvlab-stonybrook/DM-Count)
- [P2PNet Implementation](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet)
- [Generalized Loss Implementation](https://github.com/jia-wan/GeneralizedLoss-Counting-Pytorch)
- [Comprehensive Survey of Crowd Density Estimation (2025)](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ipr2.13328)
