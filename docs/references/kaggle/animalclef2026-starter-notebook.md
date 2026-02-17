# Kaggle: AnimalCLEF2026 Starter Notebook

**Slug**: picekl/animalclef2026-starter-notebook
**Type**: notebook
**Date Captured**: 2026-02-16
**Votes**: 24

## Summary

Official starter notebook from the competition organizer. Demonstrates the baseline approach for the AnimalCLEF2026 individual animal clustering task using pretrained re-identification models and DBSCAN clustering. Covers both species in the competition: loggerhead sea turtles (SeaTurtleID2022) and Texas horned lizards (TexasHornedLizards).

## Approach

The task is **open-set clustering**: given a test set of animal images, group them so each cluster corresponds to one individual. Cluster names must be prefixed with `cluster_<dataset>_`. There is no fixed set of identities — the model must discover them.

### Architecture

Two pretrained feature extractors are used, selected per species:

- **MegaDescriptor-L-384** (from `timm` hub, `BVRA/MegaDescriptor-L-384`): Used for sea turtles (and salamanders). Input size 384x384. Produces embeddings used directly for similarity.
- **MiewID v3** (`conservationxlabs/miewid-msv3`): Used for lizards (and lynx). Input size 512x512. Produces 2152-dimensional feature vectors.

No fine-tuning — both models are used purely as frozen feature extractors.

### Data Pipeline

- Images loaded via `wildlife_datasets.datasets.AnimalCLEF2026` class with `load_label=True, factorize_label=True, check_files=False`.
- Only the **test split** is used for the baseline (training set is ignored entirely).
- Data is split by `dataset` column into per-species subsets.
- Standard ImageNet normalization: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225).
- Simple resize to model input size (384 or 512), no augmentation.

### Training

N/A — no training. Purely inference with pretrained models.

### Inference / Post-Processing

1. Extract features for all test images using the chosen model (batch size 32, GPU).
2. Compute pairwise **cosine similarity** matrix for each species subset.
3. Convert similarity to distance: `distance = (max - clamp(sim, 0)) / max`.
4. Run **DBSCAN** with `metric='precomputed'` and `min_samples=2`.
5. Unclustered points (label=-1) are each assigned their own singleton cluster.
6. Per-species eps values are hand-tuned:
   - SeaTurtleID2022: eps=0.4
   - TexasHornedLizards: eps=0.24
   - LynxID2025: eps=0.3
   - SalamanderID2025: eps=0.2
7. Output: CSV with columns `image_id` and `cluster` (format: `cluster_<dataset>_<id>`).

## Key Ideas

- **Species-specific model selection**: Different pretrained models work better for different species — MegaDescriptor for turtles, MiewID for lizards/lynx.
- **Cosine similarity → distance conversion**: Clamp negatives to zero, then invert and normalize to [0, 1] range for DBSCAN compatibility.
- **Singleton fallback for DBSCAN outliers**: Any image DBSCAN labels as -1 (noise) gets its own cluster, avoiding data loss.
- **Eps sensitivity**: The notebook visualizes cluster count vs eps, showing a sharp transition — careful tuning or an adaptive method (e.g., HDBSCAN) is important.
- **No training data used**: The baseline ignores the training split entirely, leaving significant room for improvement via validation, fine-tuning, or gallery matching.

## Suggested Improvements (from notebook)

- Use the training set for hyperparameter validation.
- Apply image segmentation as preprocessing.
- Replace or combine models (MegaDescriptor + MiewID + local features like SuperPoint).
- Replace DBSCAN with HDBSCAN or another less eps-sensitive method.

## Results

- **LB Score**: Not reported in notebook
- **Local Score**: Not reported in notebook

## Connections

- **Related concepts**: [canonical-representations-for-animal-reid](../../concepts/canonical-representations-for-animal-reid.md), [local-feature-matching-for-wildlife](../../concepts/local-feature-matching-for-wildlife.md)
- **Informs experiments**: Baseline to beat for any re-ID experiment
- **Similar notebooks**: None yet
