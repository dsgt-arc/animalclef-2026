# Concept: BAKS and BAUS Evaluation Metrics

**Status**: nascent
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

BAKS (Balanced Accuracy on Known Samples) and BAUS (Balanced Accuracy on Unknown Samples) are the evaluation metrics used in AnimalCLEF for open-set animal re-identification. The final score is the geometric mean of these two metrics, ensuring that models must perform well on both identifying known individuals AND detecting novel individuals not in the database.

This dual-metric approach fundamentally shapes the solution space: a model cannot simply memorize the database (high BAKS, low BAUS) or conservatively reject everything as unknown (high BAUS, low BAKS). The geometric mean penalizes imbalance between these capabilities more severely than an arithmetic mean would.

## Motivation

Understanding these metrics is critical for:
1. **Loss function design**: We may need to explicitly optimize for both capabilities
2. **Threshold selection**: The decision boundary between "known" and "unknown" directly impacts both metrics
3. **Architecture choices**: Some approaches may naturally favor one metric over the other
4. **Validation strategy**: We need to simulate open-set conditions during development

## Background

The open-set recognition problem is fundamentally different from closed-set classification. In closed-set, we assume all test samples belong to classes seen during training. In open-set, we must also handle the "unknown" class—samples from individuals never seen before.

- [AnimalCLEF Competition Overview](docs/references/literature/2025-12-24-animalclef-competition-overview.md)
- [Wildlife Datasets Toolkit](docs/references/literature/2025-12-24-wildlife-datasets-toolkit.md)
- [LightGlue & SuperPoint](docs/references/literature/2025-12-24-lightglue-superpoint-local-features.md)

## Open Questions

- How is "balanced" accuracy computed? Per-individual weighting, or macro-averaging across classes?
- What is the class distribution in the test set? Heavy imbalance would significantly impact metric interpretation
- What baseline thresholding strategies were used by top teams?
- How sensitive is the geometric mean to small changes in BAKS vs BAUS?
- Are there existing out-of-distribution detection methods that naturally optimize for BAUS?

## Testable Hypotheses

1. **Threshold sensitivity**: The optimal decision threshold (for known vs unknown) varies significantly across species due to different embedding space characteristics
2. **Geometric mean bias**: Models optimized for standard cross-entropy will have systematically higher BAKS than BAUS, requiring explicit unknown detection mechanisms
3. **Confidence calibration**: Better calibrated models (lower ECE) will achieve better BAUS without sacrificing BAKS

## Connections

- **Based on**:
  - [docs/references/literature/2025-12-24-animalclef-competition-overview.md](../references/literature/2025-12-24-animalclef-competition-overview.md)
  - [docs/references/literature/2025-12-25-animalclef-2025-winner-solutions.md](../references/literature/2025-12-25-animalclef-2025-winner-solutions.md) - 2nd place: 67.42% private score
- **Related to**:
  - Open-set recognition, out-of-distribution detection, metric learning
  - [docs/concepts/local-feature-matching-for-wildlife.md](local-feature-matching-for-wildlife.md)
  - [docs/concepts/canonical-representations-for-animal-reid.md](canonical-representations-for-animal-reid.md)
  - [docs/concepts/calibration-and-uncertainty-quantification.md](calibration-and-uncertainty-quantification.md)
  - [docs/concepts/conformal-prediction-open-set-reid.md](conformal-prediction-open-set-reid.md)
- **Could lead to**: Experiments on threshold selection strategies, loss functions that jointly optimize BAKS/BAUS

## Notes

### Geometric Mean Properties

If BAKS = 0.9 and BAUS = 0.5:
- Arithmetic mean = 0.70
- Geometric mean = 0.67

If BAKS = 0.8 and BAUS = 0.8:
- Arithmetic mean = 0.80
- Geometric mean = 0.80

The geometric mean equals the arithmetic mean only when both values are equal, and is always less than or equal to the arithmetic mean. This creates strong pressure for balanced performance.

### Potential Approaches

1. **Two-stage**: First classify known vs unknown, then identify among known
2. **Threshold-based**: Use embedding distance/similarity with learned threshold
3. **Prototype networks**: Compare to class prototypes, reject if max similarity below threshold
4. **Outlier detection**: Train unknown detector on embedding space
