# Concept: Calibration and Uncertainty Quantification for Re-ID

**Status**: developing
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

For open-set animal re-identification, raw similarity scores from different models (MegaDescriptor, LightGlue, etc.) need **calibration** before fusion or thresholding. Isotonic regression is the current default (used in WildFusion), but there are potentially better alternatives: **conformal prediction** for coverage guarantees, **beta calibration** for handling skewed score distributions, **Venn-Abers** for multiprobabilistic validity, and **quantile-based methods** for rank-aware calibration. The right calibration method can improve both BAKS (by better ranking known individuals) and BAUS (by better distinguishing known from unknown).

## Motivation

**Why calibration matters for AnimalCLEF:**
1. **Score fusion**: Global (MegaDescriptor) and local (LightGlue) scores have different ranges/distributions
2. **Open-set detection**: Need calibrated confidence to decide "known vs unknown"
3. **Threshold selection**: Uncalibrated scores make optimal threshold selection impossible
4. **Model comparison**: Can't compare scores across different models without calibration

**Current approach (WildFusion):**
- Isotonic regression + PCHIP interpolation
- Equal-weight averaging of calibrated scores
- Works well but is it optimal for ranking?

**The isotonic regression limitation:**
- Can introduce ties (piecewise constant)
- Doesn't preserve ranking perfectly
- May overfit with small calibration sets
- No coverage guarantees

## Background

### Calibration Fundamentals

A classifier is **well-calibrated** if when it predicts 80% confidence, it's correct 80% of the time.

**Expected Calibration Error (ECE):**
```
ECE = Σ (|B_m| / n) × |acc(B_m) - conf(B_m)|
```
Where B_m are confidence bins, acc is accuracy, conf is average confidence.

### Common Calibration Methods

| Method | Type | Pros | Cons |
|--------|------|------|------|
| **Temperature Scaling** | Parametric (1 param) | Simple, preserves ranking | Limited expressiveness |
| **Platt Scaling** | Parametric (sigmoid) | Works for SVMs | Can uncalibrate already-calibrated |
| **Isotonic Regression** | Non-parametric | Powerful, corrects any monotonic distortion | Overfits small data, introduces ties |
| **Beta Calibration** | Parametric (3 params) | Handles skewed scores, includes identity | More complex than Platt |
| **Histogram Binning** | Non-parametric | Simple | Loses information within bins |
| **Venn-Abers** | Non-parametric | Guaranteed calibration | Multiprobabilistic (outputs interval) |

### WildFusion's Approach

```python
# 1. Compute raw scores
local_score = count_matches(lightglue(img1, img2), threshold=μ)
global_score = cosine_similarity(megadescriptor(img1), megadescriptor(img2))

# 2. Calibrate each score type via isotonic regression
cal_local = isotonic_regression.fit(local_scores, labels).predict(local_score)
cal_global = isotonic_regression.fit(global_scores, labels).predict(global_score)

# 3. Fuse with equal weights
fused_score = 0.5 * cal_local + 0.5 * cal_global
```

Results: 84% accuracy with calibration vs 76% without.

## Open Questions

- Does isotonic regression hurt ranking compared to strictly monotonic methods?
- Can conformal prediction provide BAUS guarantees (coverage on unknowns)?
- Is beta calibration better for the skewed distributions typical in re-ID?
- Can we learn optimal fusion weights instead of equal weighting?
- How does calibration set size affect different methods?
- Can we use the calibration uncertainty itself as a signal for open-set detection?

## Testable Hypotheses

1. **Beta > Isotonic for re-ID**: Beta calibration will outperform isotonic regression on re-ID tasks because similarity score distributions are typically skewed (many low scores, few high)

2. **Conformal for BAUS**: Conformal prediction with quantile-based nonconformity scores will provide better BAUS by giving valid coverage guarantees on "unknown" predictions

3. **Rank preservation matters**: Strictly monotonic calibration (temperature scaling, beta) will yield better ranking metrics (mAP, Rank-1) than isotonic regression

4. **Calibration uncertainty as signal**: The width of Venn-Abers prediction intervals correlates with whether an individual is known or unknown

5. **Quantile regression for fusion**: Learning fusion weights via quantile regression (predicting median rank rather than probability) will be more robust than probability-based fusion

## Connections

- **Based on**:
  - [docs/references/literature/2025-12-25-animalclef-2025-winner-solutions.md](../references/literature/2025-12-25-animalclef-2025-winner-solutions.md) - WildFusion +21pp, calibration critical
  - [docs/references/literature/2025-12-24-wildlife-datasets-toolkit.md](../references/literature/2025-12-24-wildlife-datasets-toolkit.md)
  - [WildFusion paper](https://arxiv.org/abs/2408.12934)
  - [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
  - [Beta Calibration](https://proceedings.mlr.press/v54/kull17a.html)
- **Related to**:
  - [docs/concepts/baks-baus-evaluation-metrics.md](baks-baus-evaluation-metrics.md)
  - [docs/concepts/local-feature-matching-for-wildlife.md](local-feature-matching-for-wildlife.md)
  - [docs/concepts/conformal-prediction-open-set-reid.md](conformal-prediction-open-set-reid.md)
- **Could lead to**: Experiments comparing calibration methods, conformal prediction for open-set

## Notes

### Methods Worth Investigating

#### 1. Beta Calibration

Addresses isotonic/Platt limitations for skewed distributions:

```python
# Beta calibration: 3 parameters (a, b, c)
# Maps score s ∈ [0,1] to calibrated probability
def beta_calibrate(s, a, b, c):
    # Can produce sigmoid, inverse-sigmoid, or identity
    return 1 / (1 + exp(c) * ((1-s)/s)**a * (s/(1-s))**b)
```

**Key property**: If classifier is already calibrated, beta calibration learns identity (a=b=1, c=0).

**Python**: `pip install betacal`

#### 2. Conformal Prediction for Retrieval

Recent work on **Conformal Ranked Retrieval (CoRR)** applies conformal prediction to ranking:

```python
# Nonconformity score for retrieval
def nonconformity(query, gallery, true_match_idx):
    similarities = compute_similarities(query, gallery)
    rank = get_rank(similarities, true_match_idx)
    return rank  # Or: 1 - similarity[true_match_idx]

# Calibration: compute nonconformity on held-out set
cal_scores = [nonconformity(q, g, y) for q, g, y in calibration_set]

# Prediction: return all gallery items with score ≤ quantile
def predict_set(query, gallery, alpha=0.1):
    threshold = quantile(cal_scores, 1 - alpha)
    return [i for i, sim in enumerate(similarities) if rank(i) <= threshold]
```

**Guarantee**: The returned set contains the true match with probability ≥ 1-α.

#### 3. Conformal Prediction for Open-Set

Paper: [Conformal Inference for Open-Set and Imbalanced Classification](https://arxiv.org/abs/2510.13037)

Key insight: Treat "unknown" not as an outlier but as an unseen label. Use feature-based p-values:
```python
def is_unknown(query_features, gallery_features, alpha=0.05):
    # Compare query to gallery distribution
    p_value = compute_conformal_pvalue(query_features, gallery_features)
    return p_value < alpha  # Reject if too different from gallery
```

#### 4. Venn-Abers Predictors

Output **interval** of probabilities [p_low, p_high] with validity guarantee:

```python
from venn_abers import VennAbersCalibrator

calibrator = VennAbersCalibrator()
calibrator.fit(scores, labels)

# Returns interval, not point estimate
p_low, p_high = calibrator.predict(new_score)

# Width indicates uncertainty
uncertainty = p_high - p_low
```

**Idea for BAUS**: Large uncertainty (wide interval) → likely unknown individual.

#### 5. Quantile-Based Ranking Calibration

Instead of calibrating to probability, calibrate to **expected rank**:

```python
from sklearn.ensemble import GradientBoostingRegressor

# Quantile regression: predict median rank
qr = GradientBoostingRegressor(loss='quantile', alpha=0.5)
qr.fit(features, true_ranks)

# Predict expected rank for new query
expected_rank = qr.predict(query_features)
```

**Advantage**: Directly optimizes ranking rather than probability.

#### 6. Focal Loss for Training

Train with focal loss to get better-calibrated base models:

```python
def focal_loss(pred, target, gamma=2.0):
    ce = F.cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()
```

**Result**: Models trained with focal loss are less overconfident, reducing need for post-hoc calibration.

### Comparison Framework

```python
from sklearn.calibration import calibration_curve
from netcal.metrics import ECE
from netcal.binning import IsotonicRegression, HistogramBinning
from netcal.scaling import TemperatureScaling, BetaCalibration

methods = {
    'temperature': TemperatureScaling(),
    'platt': LogisticCalibration(),
    'isotonic': IsotonicRegression(),
    'beta': BetaCalibration(),
    'histogram': HistogramBinning(),
}

for name, calibrator in methods.items():
    calibrator.fit(val_scores, val_labels)
    cal_scores = calibrator.transform(test_scores)

    ece = ECE().measure(cal_scores, test_labels)
    auc = roc_auc_score(test_labels, cal_scores)
    rank1 = compute_rank1(cal_scores, ...)

    print(f"{name}: ECE={ece:.4f}, AUC={auc:.4f}, Rank-1={rank1:.4f}")
```

### Fusion Weight Learning

Instead of equal weights, learn optimal weights:

```python
# Weighted fusion with learned weights
class LearnedFusion(nn.Module):
    def __init__(self, n_scores):
        self.weights = nn.Parameter(torch.ones(n_scores) / n_scores)

    def forward(self, calibrated_scores):
        # Softmax to ensure weights sum to 1
        w = F.softmax(self.weights, dim=0)
        return (w * calibrated_scores).sum()

# Train to maximize ranking metric (e.g., mAP)
```

### Relevance to AnimalCLEF

| Aspect | Current (WildFusion) | Potential Improvement |
|--------|---------------------|----------------------|
| Calibration | Isotonic | Beta (handles skew) |
| Fusion | Equal weights | Learned weights |
| Open-set | Threshold on score | Conformal p-values |
| Uncertainty | None | Venn-Abers intervals |
| Training | Cross-entropy | Focal loss |

### Key Papers

```
@inproceedings{guo2017calibration,
  title={On Calibration of Modern Neural Networks},
  author={Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q},
  booktitle={ICML},
  year={2017}
}

@inproceedings{kull2017beta,
  title={Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers},
  author={Kull, Meelis and Silva Filho, Telmo and Flach, Peter},
  booktitle={AISTATS},
  year={2017}
}

@inproceedings{romano2019conformalized,
  title={Conformalized quantile regression},
  author={Romano, Yaniv and Patterson, Evan and Candes, Emmanuel},
  booktitle={NeurIPS},
  year={2019}
}

@article{vovk2012venn,
  title={Venn-Abers predictors},
  author={Vovk, Vladimir and Petej, Ivan},
  journal={UAI},
  year={2014}
}

@inproceedings{mukhoti2020focal,
  title={Calibrating Deep Neural Networks using Focal Loss},
  author={Mukhoti, Jishnu and Kulharia, Viveka and Sanber, Amartya and Stuber, Vincent and Torr, Philip and Dokania, Puneet},
  booktitle={NeurIPS},
  year={2020}
}
```

### Libraries

- **netcal**: `pip install netcal` - comprehensive calibration library
- **betacal**: `pip install betacal` - beta calibration
- **mapie**: `pip install mapie` - conformal prediction
- **crepes**: `pip install crepes` - conformal regressors and predictors
- **venn-abers**: implementations available on GitHub
