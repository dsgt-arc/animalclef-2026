# Reference: Whale Shark ID dataset (LILA)

**Source**: https://lila.science/datasets/whale-shark-id
**Date Captured**: 2026-01-20
**Type**: documentation

## Summary

Whale Shark ID is a photo-identification dataset of whale sharks (Rhincodon typus) collected at Ningaloo Marine Park (1995-2008). It provides images annotated with bounding boxes, viewpoints, and individual IDs to support re-identification research. The dataset is released in COCO format and includes download links and licensing guidance.

## Key Points

- 7,888 photos from 2,441 encounters representing 543 identified individuals.
- Images include axis-aligned bounding boxes, viewpoint labels, and metadata fields like rotation (theta), category ID, and individual string ID.
- Distributed as COCO with a single train split; val/test are empty to encourage custom split design.
- Images are resized to a maximum dimension of 3,000 pixels.
- Licensed under CDLA Permissive; citation provided for published use.

## Relevant Sections

### Overview

The dataset combines whale shark sightings from 464 contributors and includes annotations for individual identification. Bounding boxes are provided around each visible whale shark and viewpoints are labeled (left, right, etc.). Individual IDs were derived via spot pattern recognition followed by manual verification.

### Data format

Data is released in COCO format with flat image folders and accompanying metadata. The dataset uses a single train split and leaves val/test empty by design. Metadata includes bbox, rotation (theta), viewpoint, species/category ID, source image ID, individual string ID, and temporal ordering with anonymized photographer IDs.

### Local dataset structure (repo)

Current repository layout under `data/whalesharkid/`:

```
data/whalesharkid/
  whaleshark.coco/
    annotations/
      instances_test2020.json
      instances_train2020.json
      instances_val2020.json
    images/
      train2020/
        *.jpg
```

The repo listing shows images under `images/train2020/`; no other image split directories are listed alongside it.

### Citation, license, and contact

The dataset is published by Wild Me and released under the CDLA Permissive license. The site requests citation of Holmberg J, Norman B, Arzoumanian Z. (2009) in Endangered Species Research. Contact: info@wildme.org.

### Download links

The dataset is available as a 6GB whaleshark.coco.tar.gz file via GCP, Azure, and AWS mirrors.

## Connections

- **Related concepts**: none
- **Informs experiments**: none

## Raw Notes

- COCO format uses axis-aligned bbox; includes rotation and viewpoint fields.
- Train split only; val/test empty to encourage custom splitting.
