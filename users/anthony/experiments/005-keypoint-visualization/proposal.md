# Experiment 005: Keypoint Feature Visualization

## Goal

Visualize where SuperPoint, ALIKED, and SIFT place keypoints on images from
each AnimalCLEF species. This enables informed decisions about keypoint
filtering, weighting, and ranking in the WildFusion pipeline (experiment 004).

## Approach

1. Select representative images per species (stratified by orientation)
2. Extract keypoints with each extractor (512 max, same settings as 004)
3. Save raw keypoint data as JSON for analysis
4. Generate overlay visualizations with confidence-colored keypoints
5. Create side-by-side comparison grids (original + 3 extractors)

## Expected Output

- `artifacts/keypoints/` — JSON files with keypoint positions and scores
- `artifacts/overlays/` — Individual extractor visualizations per image
- `artifacts/comparisons/` — 1x4 comparison grids per image
