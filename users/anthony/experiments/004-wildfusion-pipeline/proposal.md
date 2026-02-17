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
| Dependencies | wildlife-tools, timm, hdbscan, luigi |
| Code | Luigi task DAG (7 task modules + CLI) |

### Pipeline

The pipeline is implemented as a Luigi task DAG with per-artifact caching.
Changing cheap parameters (threshold, min_cluster_size) only reruns clustering
(seconds), not feature extraction (minutes). With `--workers 5`, all per-extractor
tasks run in parallel.

**Extractors**: 1 global (MegaDescriptor-L-384) + 4 local (SuperPoint, DISK,
ALIKED, SIFT + LightGlue). Calibration via isotonic regression when training
data is available.

#### Task DAG

```
ExtractFeatures(species, extractor, split)
 │  5 extractors x 2 splits = 10 tasks per species (GPU, minutes each)
 │  Saves FeatureDataset pickle per extractor/split.
 │
 ├───────────────────────────┐
 │                           │
 │                  FitExtractorCalibration(species, extractor)
 │                   │  1 per extractor, only for species with train data
 │                   │  Splits train 80/20 by identity, fits isotonic calibration.
 │                   │
 ├───────────────────┤
 │                   │
ComputePriorityPairs(species, B)
 │  Uncalibrated MegaDescriptor cosine similarity → top-B shortlist.
 │  Shared across all extractors (runs once per species).
 │                   │
 ├───────────────────┤
 │                   │
ComputeExtractorScores(species, extractor, B)
 │  5 tasks per species (parallelizable with --workers)
 │  Scores shortlisted pairs with one calibrated pipeline.
 │  Saves per-extractor .npy score matrices.
 │
ComputeFusedSimilarity(species, B)
 │  Averages 5 per-extractor score matrices → fused .npy.
 │  Saves metadata (test_image_ids, train_identities).
 │  CPU-only, seconds.
 │
GalleryMatchAndCluster(species, threshold, min_cluster_size, B)
 │  Gallery match (if train) → HDBSCAN cluster remainder.
 │  Outputs per-species submission CSV. CPU-only, seconds.
 │  ** Changing threshold/min_cluster_size only reruns from here. **
 │
MergeSubmission(threshold, min_cluster_size, B)
    Concatenates 4 per-species CSVs → submission.csv
```

#### Artifacts

```
artifacts/
  submission.csv
  LynxID2025/                                    # species with train data
    features/{extractor}_{split}.pkl             # 10 files (5 extractors x 2 splits)
    calibration/{extractor}.pkl                  # 5 files
    similarity/priority_pairs_{pair}_B20.pkl     # 2 files (test_test, test_train)
    similarity/{extractor}_{pair}_B20.npy        # 10 files (5 extractors x 2 pairs)
    similarity/fused_{pair}_B20.npy              # 2 files
    similarity/metadata_B20.pkl                  # 1 file
    results/submission_t0.5_mcs2_B20.csv         # 1 file
  TexasHornedLizards/                            # discovery-only species
    features/{extractor}_test.pkl                # 5 files (no train)
    similarity/priority_pairs_test_test_B20.pkl  # 1 file
    similarity/{extractor}_test_test_B20.npy     # 5 files
    similarity/fused_test_test_B20.npy           # 1 file
    similarity/metadata_B20.pkl                  # 1 file
    results/submission_t0.5_mcs2_B20.csv         # 1 file
```

#### Module Layout

```
src/wildfusion_pipeline/
  cli.py                 # Typer CLI wrapping luigi.build()
  tasks/
    base.py              # BaseTask, constants (SPECIES_WITH_TRAIN, ALL_SPECIES, EXTRACTOR_NAMES)
    builders.py          # LOCAL_EXTRACTORS, build_extractor, build_matcher, build_pipeline
    extract.py           # ExtractFeatures
    calibrate.py         # FitExtractorCalibration
    similarity.py        # ComputePriorityPairs, ComputeExtractorScores, ComputeFusedSimilarity
    cluster.py           # GalleryMatchAndCluster, gallery_match, cluster_similarity
    submission.py        # MergeSubmission
```

#### CLI Usage

```bash
# Per-species (submit 4 SLURM jobs in parallel):
for sp in LynxID2025 SalamanderID2025 SeaTurtleID2022 TexasHornedLizards; do
    sbatch --job-name="wf-$sp" jobs/run-species.sbatch "$sp"
done

# After all complete, merge:
uv run wf-run merge --data-root ~/scratch/animalclef-2026/data/animal-clef-2026

# Re-cluster with different threshold (seconds, no re-extraction):
uv run wf-run species LynxID2025 --data-root ... --threshold 0.3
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
- **Future**: [MambaGlue](https://github.com/vulus98/MambaGlue) as LightGlue replacement — SSM-based matcher with linear complexity, should be faster for large pair counts
