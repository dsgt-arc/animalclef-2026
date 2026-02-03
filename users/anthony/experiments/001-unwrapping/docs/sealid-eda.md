# SealID Dataset: Exploratory Data Analysis

The SealID dataset (Saimaa Ringed Seal Re-identification Database) is used as the
target dataset for the pelage unwrapping experiment. This document summarizes the
dataset structure and key statistics.

**Reference**: Nepovinnykh et al., "SealID: Saimaa Ringed Seal Re-Identification
Database", Sensors 22(19), 2022. DOI: 10.3390/s22197602

**License**: CC BY 4.0

## Overview

| Metric | Value |
|--------|-------|
| Total full images | 2,080 |
| Total patches | 6,553 |
| Unique seal identities | 57 |
| Image format (full) | JPEG |
| Typical resolution | 2560 x 1920 |
| Resolution range | 667-4096 x 416-4096 |

The dataset captures Saimaa ringed seals from automatic camera traps over a 10-year
period (2010-2019). Images include variations in illumination, pose, wet vs. dry
fur, and low contrast between ring patterns and pelage.

## Dataset Splits

### Re-identification split

Used by this experiment for the matching evaluation task.

| Split | Images | Purpose |
|-------|--------|---------|
| Database | 430 (21%) | Reference gallery |
| Query | 1,650 (79%) | Probe images to match |

### Segmentation split

| Split | Images |
|-------|--------|
| Training | 832 (40%) |
| Testing | 832 (40%) |
| Validation | 416 (20%) |

### Patches split

| Split | Patches |
|-------|---------|
| Training | 5,717 (87%) |
| Testing | 836 (13%) |

![Split distributions](split_distributions.png)

## Identity Distribution

The 57 individual seals have uneven representation in the dataset.

| Statistic | Value |
|-----------|-------|
| Min images per identity | 11 |
| Max images per identity | 133 |
| Mean | 36.5 |
| Median | 29.0 |

The distribution is right-skewed: most seals have 20-40 images, but a few
are heavily represented with over 100 images.

![Images per identity (sorted)](identity_distribution.png)

![Histogram of images per identity](images_per_identity_hist.png)

## Database vs Query per Identity

Each seal has images in both the database (reference) and query (probe) sets,
but the query set is substantially larger for most identities.

![Database vs query split per identity](db_vs_query.png)

## Sample Images

A 3x4 grid of sample seal images from the dataset:

![Sample images](sample_images.png)

## Relevance to Experiment 001

This experiment uses the **full images** (not patches) with the **re-identification
split** (database vs. query). The pipeline:

1. Extracts surface normals from the 2,080 full images using Metric3Dv2
2. Trains a UV mapping network to unwrap seal pelage patterns
3. Evaluates re-identification using DISK+LightGlue on unwrapped textures

The class imbalance (11-133 images per seal) and the 4:1 query-to-database ratio
make this a challenging re-identification benchmark.
