# Results: Global Baseline (GZGC, MegaDescriptor-L-384)

**Date Completed**: 2026-01-22
**Author**: evan

## Summary

Completed the MegaDescriptor-L-384 baseline with and without bbox cropping on GZGC. Bbox crops deliver a dramatic top-1 accuracy jump from 31.95% to 91.73% (+59.77 pp) while ECE increases only slightly (+0.0016). The WildFusion paper reports only the 17-dataset average for MegaDescriptor-L-384, so competitiveness against the paper baseline remains unverified.

**Verdict**: inconclusive (bbox effect confirmed, paper baseline comparison pending)

## Observations

### Quantitative

| Metric | Baseline (no bbox) | Result (bbox) | Delta (bbox - no bbox) |
|--------|-------------------|---------------|-------------------------|
| Top-1 accuracy | 0.3195 (31.95%) | 0.9173 (91.73%) | +0.5977 (+59.77 pp) |
| ECE | 0.04816 | 0.04976 | +0.00160 |
| Total eval wall time (s) | 1.3579 | 1.3903 | +0.0324 |

### Qualitative

- Bbox cropping is the dominant performance lever; the gain dwarfs all other effects in this baseline.
- Calibration remains stable despite the accuracy jump, indicating the gain is driven by improved retrieval quality.
- The dataset provides bounding boxes but not for every image; the large lift suggests the available boxes are highly informative.

### Run Configuration

| Setting | Value |
|---------|-------|
| Dataset | GiraffeZebraID (GZGC), train ratio 0.8, val ratio of test 0.5 |
| Split protocol | Closed-set split; test split divided 0.5/0.5 into val/test (WildFusion evaluation protocol) |
| Split sizes | n_train=5422, n_val=1237, n_test=266 |
| Extractor | MegaDescriptor-L-384 |
| Similarity | cosine |
| Calibration | isotonic |
| k | 1 |
| mu | 0.45 |
| Seed | 0 |
| Device | cuda |
| Num workers | 8 (timing metadata) |

## Analysis

The bbox variant produces an unusually large accuracy improvement (+59.77 pp), confirming the hypothesis that bbox crops materially shift accuracy on GZGC. ECE rises only marginally, so bbox helps retrieval without meaningfully improving calibration. The WildFusion paper reference currently captured in `docs/references/literature/2026-01-02-wildfusion-calibrated-similarity-fusion.md` does not report a GZGC-specific MegaDescriptor baseline, so competitiveness against the paper baseline cannot be assessed yet.

### Confounders

- Single split/seed; variance is unknown.
- Dataset-specific MegaDescriptor baseline is not recorded in the references, so the +/-5 pp criterion is untested.
- The GZGC reference notes some images lack bounding boxes (`docs/references/literature/2026-01-20-great-zebra-giraffe-id-dataset.md`); bbox gains depend on coverage and box quality.

## Artifacts

| Type | Location |
|------|----------|
| Results JSON (no bbox) | `users/evan/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json` |
| Results JSON (bbox) | `users/evan/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox.json` |
| Timing JSON (no bbox) | `users/evan/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_timing.json` |
| Timing JSON (bbox) | `users/evan/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/artifacts/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0_bbox_timing.json` |
| Analysis notes | `users/evan/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/analysis-24948.md` |
| Training script | `users/evan/experiments/wildfusion-baseline/global/004-gzgc-megadescriptor-l/train.sbatch` |

## Next Steps

- [ ] Locate a GZGC-specific MegaDescriptor-L-384 baseline (if available) and compute deltas.
- [ ] Re-run with 2-3 additional seeds to validate the bbox uplift.
- [ ] Check bbox coverage to understand why the no-bbox baseline is so low.

**Leads to**: fusion baselines
