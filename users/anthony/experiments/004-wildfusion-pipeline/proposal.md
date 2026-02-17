# Proposal: WildFusion Clustering Pipeline

**Status**: proposed
**Created**: 2026-02-17
**Author**: anthony

## Hypothesis

WildFusion (calibrated multi-model similarity fusion) with HDBSCAN clustering
will produce better individual-animal clusters than the starter notebook baseline
(single MegaDescriptor + DBSCAN) for the AnimalCLEF2026 open-set clustering task.

## Background

The AnimalCLEF2026 starter notebook uses a single pretrained model per species
with DBSCAN and hand-tuned eps values. WildFusion (Cermak et al., 2024) improves
re-identification by:

- Fusing global descriptors (MegaDescriptor-L-384) with multiple local feature
  matchers (SuperPoint, DISK, ALIKED, SIFT + LightGlue)
- Calibrating heterogeneous similarity scores into comparable probabilities via
  isotonic regression
- Averaging calibrated scores for a robust combined similarity

This experiment adapts WildFusion from closed-set retrieval to open-set clustering
by feeding the fused similarity matrix into HDBSCAN instead of nearest-neighbor
lookup.

## Method

### Approach

1. **Per-species processing**: split test data by `dataset` column
2. **WildFusion similarity**: 1 global + 4 local pipelines, calibrated when
   training data is available (SeaTurtleID2022, SalamanderID2025, LynxID2025)
3. **HDBSCAN clustering**: convert similarity to distance, cluster with
   `metric='precomputed'`, assign singletons to noise points
4. **Output**: `submission.csv` with `image_id` and `cluster` columns

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF2026 competition data |
| Compute | 1x RTX 6000, ~4 hours |
| Dependencies | wildlife-tools, timm, hdbscan |
| Code | Single CLI module (~150 lines) |

### Pipeline

```
metadata.csv
    │
    ├── per species:
    │   ├── build WildFusion (global + 4 local pipelines)
    │   ├── if train data: fit isotonic calibration
    │   ├── compute NxN similarity matrix
    │   ├── similarity → distance → HDBSCAN
    │   └── assign singleton clusters to noise
    │
    └── submission.csv (image_id, cluster)
```

### Variables

- **Independent**: number of local matchers, calibration method, min_cluster_size
- **Dependent**: clustering quality (ARI, NMI), leaderboard score
- **Controlled**: same test data, same pretrained models

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| LB Score | Kaggle leaderboard score |
| ARI | Adjusted Rand Index vs ground truth (if available) |
| NMI | Normalized Mutual Information |
| N_clusters | Number of clusters discovered per species |

### Baseline

- AnimalCLEF2026 starter notebook (MegaDescriptor + DBSCAN)

### Success Criteria

- **Confirm if**: LB score improves over starter notebook baseline
- **Reject if**: WildFusion similarity is too slow for full test set, or
  HDBSCAN produces worse clusters than tuned DBSCAN

## Limitations

- HDBSCAN has its own hyperparameters (min_cluster_size) that may need tuning
- Uncalibrated fusion for species without training data may hurt more than help
  (cosine similarities and match counts are on different scales)
- Local feature matching is O(N^2) and may be slow for large test sets
- No image segmentation preprocessing (background may confuse matchers)

## Connections

- **Builds on**: [WildFusion paper](../../../docs/references/literature/2026-01-02-wildfusion-calibrated-similarity-fusion.md)
- **Baseline**: [AnimalCLEF2026 starter notebook](../../../docs/references/kaggle/animalclef2026-starter-notebook.md)
- **Could combine with**: SAM3 segmentation masks, fine-tuned models
