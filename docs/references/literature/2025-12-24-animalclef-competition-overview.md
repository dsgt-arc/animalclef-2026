# Reference: AnimalCLEF Competition Overview (2025-2026)

**Source**: https://www.imageclef.org/AnimalCLEF2025, https://www.kaggle.com/competitions/animal-clef-2025
**Date Captured**: 2025-12-24
**Type**: documentation

## Summary

AnimalCLEF is an individual animal re-identification challenge within LifeCLEF, first launched in 2025. The task involves open-set re-identification: determining whether a query animal image belongs to a known individual in a database or represents a new individual. The 2025 edition attracted 270 participants across 230 teams, with 136 outperforming the MegaDescriptor baseline.

## Key Points

- **Open-set re-identification task**: Must handle both known individuals (in database) and unknown individuals (not in database)
- **Evaluation metric**: Geometric mean of BAKS (balanced accuracy on known samples) and BAUS (balanced accuracy on unknown samples)
- **Test species (2025)**: Loggerhead sea turtles, salamanders, and Eurasian lynxes
- **Pre-training dataset**: WildlifeReID-10k (~140,000 images of 10,000+ individuals across 36 wildlife re-ID datasets)
- **Strong baseline**: MegaDescriptor - 136 of 270 participants beat this baseline

## Relevant Sections

### Task Structure

The test dataset is split into two main subsets:
- **Database**: Contains labeled data about known individuals
- **Query set**: Images where the task is to determine if the individual is known (present in database) or new (not in database)

This open-set formulation is more realistic for wildlife monitoring scenarios where new individuals are frequently encountered.

### Evaluation Metrics

The competition uses a balanced approach to evaluate both aspects of the task:
- **BAKS**: Balanced accuracy on known samples - measures ability to correctly identify individuals already in the database
- **BAUS**: Balanced accuracy on unknown samples - measures ability to correctly flag new individuals not in the database
- **Final score**: Geometric mean of BAKS and BAUS, ensuring both capabilities must be strong

### WildlifeReID-10k Dataset

A comprehensive pre-training resource containing:
- ~140,000 images
- 10,000+ individual animals
- 36 existing wildlife re-ID datasets consolidated
- Diverse species: marine turtles, primates, birds, African herbivores, marine mammals, domestic animals

### Competition Results (2025)

- 270 participants across 230 teams
- 136 teams outperformed the MegaDescriptor baseline
- Top approaches likely used metric learning, contrastive learning, and transformer-based architectures

## Connections

- **Related concepts**: None yet (new project)
- **Informs experiments**: Baseline approaches, evaluation methodology, dataset preprocessing

## Raw Notes

### Additional Sources

- Overview paper: https://ceur-ws.org/Vol-4038/paper_231.pdf
- LifeCLEF 2025 overview: https://link.springer.com/chapter/10.1007/978-3-031-88720-8_57
- Kaggle data page: https://www.kaggle.com/competitions/animal-clef-2025/data

### AnimalCLEF 2026 Status

As of December 2025, LifeCLEF 2026 is listed on the ImageCLEF website but specific details about AnimalCLEF 2026 have not been publicly released. Expected to follow similar open-set re-identification format, potentially with new species or expanded datasets.

### Key Technical Considerations

1. Need robust embedding space that generalizes across species
2. Open-set detection requires confidence calibration or out-of-distribution detection
3. Class imbalance likely significant (some individuals have many images, others few)
4. Domain shift between training species and test species is a core challenge
