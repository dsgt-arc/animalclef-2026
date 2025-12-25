# Reference: Wildlife Datasets & Wildlife Tools Toolkit

**Source**: https://github.com/WildlifeDatasets/wildlife-datasets, https://github.com/WildlifeDatasets/wildlife-tools
**Date Captured**: 2025-12-24
**Type**: documentation

## Summary

WildlifeDatasets and WildlifeTools are companion Python libraries providing a unified interface for wildlife re-identification research. WildlifeDatasets offers 50+ standardized datasets with automatic downloading and format conversion. WildlifeTools provides the MegaDescriptor foundation model and utilities for feature extraction, similarity computation, and classification. The toolkit won Best Paper at WACV 2024.

## Key Points

- **50+ datasets** in unified format with automatic download/conversion utilities
- **MegaDescriptor**: First foundation model for wildlife re-ID, outperforms CLIP and DINOv2
- **WildlifeReID-10k**: Meta-dataset with 140k+ images of 10k+ individuals across 37 source datasets
- **Modular pipeline**: data → train → features → similarity → inference
- **Multiple model sizes**: MegaDescriptor-T-224, MegaDescriptor-L-384 available on HuggingFace

## Relevant Sections

### Installation

```bash
# Wildlife Datasets
pip install wildlife-datasets

# Wildlife Tools
pip install git+https://github.com/WildlifeDatasets/wildlife-tools
```

### Loading a Dataset

```python
from wildlife_datasets import analysis, datasets

# Download and load a dataset
datasets.MacaqueFaces.get_data('data/MacaqueFaces')
dataset = datasets.MacaqueFaces('data/MacaqueFaces')

# Access data
dataset.df           # DataFrame with individual records and image paths
dataset.summary      # Metadata (counts, timespan, licenses)
dataset.plot_grid()  # Visualization
```

### Feature Extraction with MegaDescriptor

```python
import timm
from wildlife_tools.features import DeepFeatures

# Load MegaDescriptor from HuggingFace
model_name = 'hf-hub:BVRA/MegaDescriptor-T-224'
extractor = DeepFeatures(timm.create_model(
    model_name, num_classes=0, pretrained=True))

# Extract features
query_features = extractor(dataset_query)
database_features = extractor(dataset_database)
```

### Similarity and Classification

```python
from wildlife_tools.similarity import CosineSimilarity
from wildlife_tools.inference import KnnClassifier
import numpy as np

# Compute similarity matrix
similarity_calc = CosineSimilarity()
similarity_matrix = similarity_calc(query_features, database_features)

# K-nearest neighbor classification
classifier = KnnClassifier(k=1, database_labels=db_labels)
predictions = classifier(similarity_matrix)
accuracy = np.mean(query_labels == predictions)
```

### MegaDescriptor Model Variants

| Model | Input Size | Hub Path |
|-------|------------|----------|
| Tiny | 224x224 | `hf-hub:BVRA/MegaDescriptor-T-224` |
| Large | 384x384 | `hf-hub:BVRA/MegaDescriptor-L-384` |

### Recent Features (2025)

- **Local feature matching**: SuperPoint, ALIKED, DISK, SIFT via gluefactory
- **WildFusion**: Calibrated score fusion method for improved accuracy
- **New datasets**: BristolGorillas, CattleMuzzle, CzechLynx, WildRaptorID

## Connections

- **Related concepts**: [docs/concepts/baks-baus-evaluation-metrics.md](../concepts/baks-baus-evaluation-metrics.md)
- **Informs experiments**: Baseline implementation, feature extraction pipeline, dataset loading

## Raw Notes

### Wildlife-Tools Module Structure

```
wildlife_tools/
├── data/         # ImageDataset creation from metadata
├── train/        # Fine-tuning feature extractors
├── features/     # Feature extraction (DeepFeatures, etc.)
├── similarity/   # Similarity matrix computation
└── inference/    # Predictions from similarity (KNN, ranking)
```

### Dataset Split Types

The toolkit provides:
- **Closed-set splits**: All test individuals appear in training
- **Open-set splits**: Some test individuals are novel (not in training)
- **Similarity-aware splits**: Prevent data leakage from visually similar images
- **Time-aware splits**: Respect temporal ordering of observations

### Citation

```bibtex
@InProceedings{Cermak_2024_WACV,
  author = {Čermák, Vojtěch and Picek, Lukáš and Adam, Lukáš and Papafitsoros, Kostas},
  title = {WildlifeDatasets: An Open-Source Toolkit for Animal Re-Identification},
  booktitle = {Proceedings of IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year = {2024},
  pages = {5953-5963}
}
```

### Additional Resources

- Paper: https://arxiv.org/abs/2311.09118
- WildlifeReID-10k paper: https://arxiv.org/abs/2406.09211
- Documentation: https://wildlifedatasets.github.io/wildlife-tools/
- HuggingFace models: https://huggingface.co/BVRA
