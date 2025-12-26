## 1. Package Setup

- [ ] 1.1 Create package structure (4 files)
- [ ] 1.2 Create config.py with default parameters

## 2. Cross-Validation (cv.py)

- [ ] 2.1 Implement OpenSetKFold wrapper around library's OpenSetSplit
- [ ] 2.2 Add public/private split simulation (31%/69%)
- [ ] 2.3 Implement CrossValidator runner with aggregation
- [ ] 2.4 Use wildlife_datasets.metrics.BAKS/BAUS for scoring

## 3. Baseline (baseline.py)

- [ ] 3.1 Implement MegaDescriptor feature extraction via DeepFeatures
- [ ] 3.2 Implement KNN predictor with unknown threshold
- [ ] 3.3 Add similarity computation wrapper

## 4. Diagnostics (diagnostics.py)

- [ ] 4.1 Add per-species metrics breakdown
- [ ] 4.2 Add singleton ratio analysis
- [ ] 4.3 Add public/private correlation tracking

## 5. Validation

- [ ] 5.1 Test on small subset of WildlifeReID-10k
- [ ] 5.2 Verify metrics match expected ranges
