# Results: Global Baseline (WhaleSharkID, MegaDescriptor-L-384)

**Date Completed**: 2026-01-22
**Author**: evan

## Summary

BBox cropping boosts top-1 accuracy by ~10.2 points on WhaleSharkID while slightly worsening calibration (ECE +0.0012). The split protocol follows the WildFusion evaluation setup (closed-set split with the test portion halved for validation). Competitiveness against the WildFusion paper baseline cannot be confirmed because dataset-specific baseline numbers are not recorded in the references.

**Verdict**: inconclusive

## Observations

### Quantitative

| Metric | Baseline (no bbox) | Result (bbox) | Delta (bbox - no bbox) |
|--------|-------------------|---------------|-------------------------|
| Top-1 accuracy | 0.5435 (54.35%) | 0.6458 (64.58%) | +0.1023 (+10.23 pp) |
| ECE | 0.0466 | 0.0478 | +0.0012 |
| Total eval wall time (s) | 1.5405 | 1.4843 | -0.0562 |

### Qualitative

- The bbox crop improves accuracy substantially without meaningfully changing runtime.
- Calibration slightly degrades with bbox, suggesting the gain is mostly from retrieval quality rather than score calibration.

### Run Configuration

| Setting | Value |
|---------|-------|
| Dataset | WhaleSharkID (train 0.8, val ratio of test 0.5) |
| Split protocol | Closed-set split (train_ratio=0.8) with test split 0.5/0.5 into val/test (WildFusion evaluation protocol) |
| Split sizes | n_train=6108, n_val=930, n_test=655 |
| Extractor | MegaDescriptor-L-384 |
| Similarity | cosine |
| Calibration | isotonic |
| k | 1 |
| mu | 0.45 |
| Seed | 0 |
| Device | cuda |
| Num workers | 32 (from timing metadata) |

## Analysis

The bbox variant delivers a clear accuracy gain (~10.2 points) while slightly worsening calibration, confirming the hypothesis that bbox usage shifts both accuracy and ECE. However, the broader hypothesis about being competitive with the WildFusion paper baseline remains unverified because the references only capture an overall 17-dataset average (MegaDescriptor-L-384 at 75.5%) and not a WhaleSharkID-specific score.

### Confounders

- No WhaleSharkID-specific paper baseline recorded, so the +/- 5 point success criterion cannot be tested.
- Single split/seed; variance across splits is unknown.
- The SLURM script specifies 8 workers but timing metadata reports 32, so the effective evaluation config may differ from the script.

## Artifacts

| Type | Location |
|------|----------|
| Results JSON (no bbox) | `users/evan/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json` |
| Results JSON (bbox) | `users/evan/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json` |
| Timing JSON (no bbox) | `users/evan/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_timing.json` |
| Timing JSON (bbox) | `users/evan/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json` |
| Analysis notes | `users/evan/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/analysis-24929.md` |
| Training script | `users/evan/experiments/wildfusion-baseline/global/001-ws-megadescriptor-l/train.sbatch` |

## Next Steps

- [ ] Add WhaleSharkID-specific baseline numbers from the WildFusion paper (or note they are unavailable) to complete the competitiveness check.
- [ ] Run at least one additional seed or split to validate the bbox gain.
- [ ] Confirm the intended worker count and re-run timing if needed.

**Leads to**: fusion baselines
