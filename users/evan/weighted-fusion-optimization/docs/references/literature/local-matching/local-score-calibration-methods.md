# Reference: Local Score Calibration Methods for Match-Derived Similarity

**Source**:
- https://scikit-learn.org/stable/modules/calibration.html
- https://proceedings.mlr.press/v70/guo17a.html
- https://research-information.bris.ac.uk/en/publications/beta-calibration-a-well-founded-and-easily-implemented-improvemen/
- https://virtual.aistats.org/virtual/2024/poster/6905
**Date Captured**: 2026-03-18
**Type**: paper
**Why It Matters Here**: `local.count_thresholds` only becomes truly useful if the resulting count-derived scores can be mapped into stable, comparable similarity channels across species and matcher families.

## Summary

These sources cover the main post-hoc calibration families relevant to this workspace's local match scores: sigmoid or Platt-style scaling, temperature scaling, isotonic regression, beta calibration, and newer regularized isotonic variants. The shared lesson is that raw similarity-like scores are rarely well calibrated by default, flexible calibrators can overfit on small calibration sets, and no single calibration family is universally optimal across score shapes and sample regimes. For this repo, that directly argues against treating a hard count threshold as the final score and in favor of learning a monotone mapping from count-derived features to probability-like edge scores.

## Key Takeaways

- Scikit-learn's calibration guidance says isotonic is more flexible than sigmoid but needs more data and can overfit on smaller calibration sets.
- Guo et al. show that simple post-hoc temperature scaling can be surprisingly effective, which is a useful low-variance fallback when the score distortion is mostly a scale problem.
- Kull et al. argue beta calibration is a better drop-in alternative than plain logistic calibration when score distributions are skewed, which is highly plausible for local match counts and thresholded count features.
- Berta, Bach, and Jordan propose ROC-regularized isotonic regression as a way to keep isotonic's flexibility while controlling some of its tendency to overfit the calibration set.

## Evidence Or Claims Worth Testing

- Salamander and Lynx should start with lower-variance calibrators such as `platt` or beta-style calibration before trusting plain isotonic on count-derived channels.
- SeaTurtle has enough labeled volume that isotonic or ROC-regularized isotonic is a more credible candidate there than on Salamander.
- Count-threshold modernization should treat calibrator choice as part of the search space rather than assuming one calibrator is always right for every matcher and species.

## Connections

- Related experiments: [experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision), [experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: when count-threshold features are expanded beyond a single hard count, compare `platt`, `isotonic`, and a new beta-style calibrator under nested CV; consider ROC-regularized isotonic only after standard isotonic shows signal but looks unstable.

## Confidence And Limits

- Confidence: high
- Main limitation: these sources are general calibration references, not wildlife-specific clustering studies, so the final choice still has to be made on ARI-backed local experiments.

## Raw Notes

- Practical mapping for this repo:
  - low-data species or channels: `platt` first, beta-style second
  - higher-data species or channels: `isotonic` or ROC-regularized isotonic becomes more credible
- Temperature scaling is the lightest-weight extension after the current `platt` path if the main issue is score compression rather than score shape.
