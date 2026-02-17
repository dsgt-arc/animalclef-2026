# Concept: AnimalCLEF 2026 — Discovery and Re-Identification

**Status**: developing
**Created**: 2026-02-17
**Updated**: 2026-02-17

## Idea

AnimalCLEF 2026 combines **lookup + discovery**: use the provided identity
database (for selected species) when possible, and group the remaining test
images into individuals when they do not match any known identity. The
evaluation metric is **Adjusted Rand Index (ARI)**, replacing the BAKS/BAUS
geometric mean from 2025.

This is a hybrid task — not pure re-identification (2025) and not pure
unsupervised clustering. You must handle both known individuals (match to
database) and new individuals (discover and group). Since ARI only cares about
whether images of the same individual share a cluster label, it doesn't matter
whether you "looked up" an identity or "discovered" it — only that the grouping
is correct.

## Motivation

Understanding this task is critical because:

1. **Hybrid architecture needed**: The pipeline must both match against known
   identities (for 3 species with databases) and discover new individuals
2. **ARI is the sole metric**: No separate BAKS/BAUS — a single metric
   penalizes both over-clustering and under-clustering symmetrically
3. **Training data has a dual role**: identity databases for lookup AND
   calibration data for tuning similarity scores
4. **One species has no training data at all** (TexasHornedLizards) — requires
   pure discovery

## Background

### Species and Data Structure

| Dataset | Species | Training Data | Test Data |
|---------|---------|---------------|-----------|
| LynxID2025 | Lynx lynx | Identity database provided | Known + new individuals |
| SalamanderID2025 | Salamandra salamandra | Identity database provided | Known + new individuals |
| SeaTurtleID2022 | Caretta caretta | Identity database provided | Known + new individuals |
| TexasHornedLizards | Phrynosoma cornutum | **None** | New individuals only |

For the 3 species with training data, some test images correspond to known
individuals from the database, while others are new individuals that must be
discovered and grouped. For TexasHornedLizards, all test images are new.

### 2025 vs 2026 Comparison

| Aspect | AnimalCLEF 2025 | AnimalCLEF 2026 |
|--------|-----------------|-----------------|
| Task | Open-set re-identification | Lookup + discovery (hybrid) |
| Output | Identity label or `new_individual` | Cluster assignments |
| Metric | Geometric mean of BAKS and BAUS | Adjusted Rand Index (ARI) |
| Species | 3 (turtle, salamander, lynx) | 4 (+ Texas horned lizards) |
| Training | Database for all species | Database for 3 of 4 species |
| Key challenge | Known vs unknown threshold | Grouping quality for both known and new |

### Adjusted Rand Index (ARI)

ARI measures agreement between predicted clusters and ground-truth clusters,
corrected for chance:

- **ARI = 1.0**: perfect clustering (up to label permutation)
- **ARI = 0.0**: random clustering (expected value for random assignments)
- **ARI < 0**: worse than random

Key properties:
- Invariant to cluster label permutation (cluster names don't matter)
- Penalizes both over-segmentation and under-segmentation symmetrically
- Does not require knowing the number of clusters in advance
- Can be computed with `sklearn.metrics.adjusted_rand_score`

### Submission Format

CSV with two columns:
- `image_id`: must match test-image metadata exactly
- `cluster`: predicted identity label, prefixed per species:
  - `cluster_LynxID2025_???`
  - `cluster_SalamanderID2025_???`
  - `cluster_SeaTurtleID2022_???`
  - `cluster_TexasHornedLizards_???`

Images believed to be the same individual must share the same cluster name.
Known database identities and newly discovered identities use the same format.

### Competition Details

- **Data**: Small competition dataset (< 1 GB); optional WildlifeReID-10k
  (~25 GB, ~140k images, 10k+ individuals) for pre-training
- **Pre-trained model**: MegaDescriptor-L-384 provided
- **External data**: Permitted, but must be paired with a provided-data-only run
- **Hosted on**: [Kaggle](https://www.kaggle.com/competitions/animal-clef-2026)
- **Events**: FGVC13 @ CVPR 2026 (Denver, June) + LifeCLEF @ CLEF 2026
  (Jena, September)
- **Deadline**: 30 April 2026

### References

- [AnimalCLEF 2026 Kaggle](https://www.kaggle.com/competitions/animal-clef-2026)
- [AnimalCLEF 2026 (ImageCLEF)](https://www.imageclef.org/AnimalCLEF2026)
- [AnimalCLEF2026 Starter Notebook](../references/kaggle/animalclef2026-starter-notebook.md)
- [AnimalCLEF 2025 Overview](../references/literature/2025-12-24-animalclef-competition-overview.md)
- [WildFusion paper](../references/literature/2026-01-02-wildfusion-calibrated-similarity-fusion.md)

## Open Questions

- What fraction of test images are known vs new individuals per species?
- Does ARI weight all individuals equally regardless of number of images?
- How sensitive is ARI to singleton handling? (assigning every noise point its
  own cluster vs merging nearby noise)
- For species with databases: does gallery matching + clustering outperform
  pure clustering?
- How much does image segmentation (background removal) improve ARI?
- What is the expected number of individuals per species in the test set?

## Testable Hypotheses

1. **Gallery matching boosts ARI for species with databases**: Assigning known
   identities via similarity to the database, then clustering only unknowns,
   produces higher ARI than pure clustering of all test images
2. **WildFusion > single model**: Fused similarity (global + local features)
   produces higher ARI than any single feature extractor alone
3. **HDBSCAN > DBSCAN**: Adaptive density clustering avoids manual eps tuning
   and improves ARI across all 4 species simultaneously
4. **Calibration helps clustering**: Isotonic-calibrated similarity scores
   produce more meaningful distance matrices, even though calibration was
   designed for retrieval
5. **TexasHornedLizards is hardest**: The species without training data will
   have the lowest per-species ARI contribution

## Connections

- **Supersedes**: [BAKS/BAUS evaluation metrics](baks-baus-evaluation-metrics.md)
  (2025 metric, no longer used in 2026)
- **Related to**:
  - [Local feature matching for wildlife](local-feature-matching-for-wildlife.md)
  - [Calibration and uncertainty quantification](calibration-and-uncertainty-quantification.md)
  - [WildFusion paper](../references/literature/2026-01-02-wildfusion-calibrated-similarity-fusion.md)
- **Informs experiments**:
  - [004-wildfusion-pipeline](../../users/anthony/experiments/004-wildfusion-pipeline/proposal.md)
- **Could lead to**: Gallery-augmented clustering, species-specific model
  selection (MegaDescriptor vs MiewID), cluster ensemble methods

## Notes

### Implications for Pipeline Design

The hybrid lookup + discovery task means:

- **Gallery matching IS useful** for the 3 species with databases. Test images
  that match known identities should be assigned their database cluster label.
  Remaining images are then clustered for discovery.
- **Pure clustering** is required for TexasHornedLizards (no database).
- **Training data has dual use**: (a) identity database for gallery matching,
  (b) labeled pairs for calibrating WildFusion similarity scores.
- **Cluster count is unknown**: HDBSCAN or similar handles this naturally.
- **Singleton strategy matters**: Under ARI, incorrectly splitting a true pair
  into singletons is equally bad as incorrectly merging two different
  individuals.

### Optimal Strategy (Sketch)

For species WITH training database:
1. Compute similarity between test images and database images
2. High-confidence matches → assign database identity as cluster label
3. Remaining test images → compute pairwise similarity among themselves
4. Cluster unknowns with HDBSCAN → assign new cluster labels

For species WITHOUT training database:
1. Compute pairwise similarity among all test images
2. Cluster with HDBSCAN → assign cluster labels

### ARI vs Other Clustering Metrics

| Metric | Chance-corrected | Handles variable K | Symmetric |
|--------|------------------|--------------------|-----------|
| ARI | Yes | Yes | Yes |
| NMI | Yes | Yes | Yes |
| Purity | No | No (always improves with more clusters) | No |
| V-measure | Yes | Yes | Yes |

ARI was likely chosen because it's the most standard chance-corrected metric
and is symmetric — it doesn't privilege precision over recall or vice versa.
