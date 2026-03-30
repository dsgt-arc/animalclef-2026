# Reference: WildFusion PCHIP Isotonic Calibration

**Source**:
- https://arxiv.org/abs/2408.12934
- https://arxiv.org/html/2408.12934
- https://wildlifedatasets.github.io/wildlife-tools/inference/#similarity-scores-calibration
- https://raw.githubusercontent.com/WildlifeDatasets/wildlife-tools/main/wildlife_tools/similarity/calibration.py
- https://ceur-ws.org/Vol-4038/paper_231.pdf
- https://ceur-ws.org/Vol-4038/paper_251.pdf
- https://ceur-ws.org/Vol-4038/paper_253.pdf
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html
- https://scikit-learn.org/stable/modules/calibration.html
**Date Captured**: 2026-03-19
**Type**: paper + documentation + source code
**Why It Matters Here**: This workspace already compares `platt` and plain `isotonic` on Salamander. WildFusion's public method adds a monotone cubic interpolation step on top of isotonic regression, so it is important to know whether that missing detail could explain the repo's current `platt > isotonic` results.

## Summary

WildFusion does not use plain isotonic regression exactly as implemented in this repo. The paper and the `wildlife-tools` source use isotonic regression first, then interpolate the isotonic bin centers with PCHIP, a monotone piecewise cubic Hermite interpolator. The stated reason is ranking: vanilla isotonic creates flat plateaus and ties, while WildFusion wants a strictly increasing calibration function. In this workspace, `src/animalclef_pipeline/calibrate/isotonic.py` uses only `sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")` plus a tiny epsilon tie-break and does not include `PchipInterpolator`.

## Key Takeaways

- PCHIP is a shape-preserving cubic interpolator. It smooths between monotone support points without creating the overshoot that ordinary cubic splines can introduce.
- WildFusion uses PCHIP after isotonic regression because isotonic alone is piecewise constant. That is acceptable for probability calibration, but awkward for ranking because many distinct raw scores can map to the same calibrated plateau.
- `wildlife-tools` implements this explicitly in `IsotonicCalibration`: it fits isotonic regression, evaluates the isotonic model on intermediate support points, then builds `scipy.interpolate.PchipInterpolator`.
- This repo does **not** currently implement that step. The local isotonic path is therefore not a faithful reproduction of WildFusion's isotonic-for-ranking behavior.
- The missing PCHIP step can matter most when ranking inside a shortlist is sensitive to ties or when many raw scores collapse onto isotonic plateaus.
- It should not be treated as a guaranteed fix. The scikit-learn guidance still applies: isotonic is more flexible and can overfit with small calibration sets, while Platt or sigmoid calibration is usually safer with limited calibration data.

## Evidence Or Claims Worth Testing

- If the goal is a faithful WildFusion calibration reproduction, add a new calibrator variant such as `isotonic_pchip` rather than silently treating current plain isotonic as equivalent.
- On Salamander, the current `platt > isotonic` result may still hold even after adding PCHIP, because the bigger issue can be calibration sample size and channel instability rather than interpolation alone.
- PCHIP is most worth testing on channels where plain isotonic appears promising but suffers from plateau-induced rank collapse.

## Connections

- Related code: [src/animalclef_pipeline/calibrate/isotonic.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/calibrate/isotonic.py)
- Related experiments: [experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision), [experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder), [experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## What The Sources Specifically Say

- WildFusion states that isotonic regression learns a non-decreasing piecewise-constant function and that they need a strictly increasing function for ranking and retrieval, so they interpolate isotonic bin centers with PCHIP.
- The `wildlife-tools` implementation matches that description and exposes `IsotonicCalibration(interpolate=True, strict=True)` by default.
- The AnimalCLEF 2025 overview says the second-ranked `webmaking` team used WildFusion as a calibrated global-local similarity stream and that the winning `DataBoom` team improved the WildFusion baseline with multiple local methods, better retrieval, and segmentation.
- The `webmaking` note explicitly lists WildFusion plus isotonic calibration, linear fusion, and later XGBoost/meta-thresholding.
- The `DataBoom` note describes a baseline that already included isotonic calibration, then reports gains from better retrieval, local matching diversity, segmentation, and optimized fusion weights.

## Action For This Workspace

- Default to adopt / test / ignore: test narrowly.
- Concrete follow-up: materialized at [experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check); keep the next run narrow and compare it first against the current `wt_disk_lg` `platt` winner.

## Confidence And Limits

- Confidence: high that WildFusion and `wildlife-tools` use PCHIP on top of isotonic; medium on how much it would change Salamander ARI in this repo without direct experiments.
- Main limitation: the public WildFusion paper optimizes retrieval/classification ranking quality across wildlife datasets, not AnimalCLEF 2026 clustering ARI.
