# Results: Global Baseline (GZGC, DINOv2-ViT-B/14 Pooling Sweep)

**Date Completed**: 2026-01-22
**Author**: evan

## Summary

Pooling strategy materially affects DINOv2-ViT-B/14 accuracy on GZGC: patch/max and all/avgmax tie as the best configurations, and bbox cropping delivers the largest overall lift while calibration remains steady.

**Verdict**: confirmed

## Observations

### Quantitative

| Metric | Baseline | Result | Delta |
|--------|----------|--------|-------|
| Top-1 accuracy (no bbox) | 0.2068 (auto/auto) | 0.2406 (patch/max or all/avgmax) | +0.0338 |
| Top-1 accuracy (bbox) | 0.4248 (auto/auto) | 0.4662 (patch/max or all/avgmax) | +0.0414 |
| Top-1 accuracy (bbox vs no bbox, auto/auto) | 0.2068 | 0.4248 | +0.2180 |
| ECE (no bbox, auto/auto -> best) | 0.0480 | 0.0481 | +0.0000 |

### Qualitative

- Patch/max and all/avgmax are tied for best accuracy in both bbox and non-bbox runs.
- Patch/first is the weakest pooling choice (0.1805 without bbox, 0.2669 with bbox).
- Accuracy ranges are narrow without bbox (0.1805–0.2406) and wider with bbox (0.2669–0.4662).
- ECE stays essentially flat around 0.048 across all poolings and bbox settings.
- Timing logs show ~1.6s wall time per evaluation, with calibration dominating runtime; split sizes are train=5422, val=1237, test=266.

## Analysis

The sweep confirms the hypothesis: moving away from auto pooling yields clear gains, especially when incorporating patch tokens with max or avgmax reductions. The strong uplift from bbox cropping mirrors the GZGC dataset’s background clutter and aligns with the expectation that focusing on animal pixels improves global embeddings. Calibration remains stable with isotonic regression, so pooling choices appear to influence representation quality rather than score calibration.

### Confounders

- Single-seed experiment; gains may vary with different splits.
- Some GZGC images have missing boxes, which may dilute bbox improvements for those samples.
- The test set is small (266 images), so sub-2pp differences may be noisy.

## Artifacts

| Type | Location |
|------|----------|
| Results JSON | `users/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/*.json` |
| Timing JSON | `users/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/*_timing.json` |
| Slurm logs | `users/evan/experiments/wildfusion-baseline/global/005-gzgc-dinov2-vitb14-pooling/artifacts/slurm-wf-glb-gzgc-dinov2-*.out` |
| Code | `users/evan/src/wildfusion_baseline` |

## Next Steps

- [ ] Re-run patch/max and all/avgmax with another seed to confirm stability.
- [ ] Use the best pooling choice in WildFusion fusion baselines to see if gains transfer.
- [ ] Validate bbox gains on another dataset with reliable boxes.

**Leads to**: fusion baselines

## References

- `docs/references/literature/2026-01-02-wildfusion-calibrated-similarity-fusion.md`
- `docs/references/literature/2026-01-20-great-zebra-giraffe-id-dataset.md`
