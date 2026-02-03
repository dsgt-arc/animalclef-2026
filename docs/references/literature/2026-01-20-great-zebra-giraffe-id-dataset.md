# Reference: Great Zebra and Giraffe Count and ID dataset (LILA)

**Source**: https://lila.science/datasets/great-zebra-giraffe-id
**Date Captured**: 2026-01-20
**Type**: documentation

## Summary

Great Zebra and Giraffe Count and ID (GZGC) is a photo-identification dataset of plains zebras and Masai giraffes collected during a two-day census in Nairobi National Park (Feb 28-Mar 1, 2015). It provides bounding boxes, viewpoints, and individual IDs for re-identification research, distributed in COCO format with a train-only split.

## Key Points

- 4,948 images from the 2015 Great Zebra and Giraffe Count with 27 teams and 55 photographers.
- Bounding boxes are provided for animals with ID metadata; some images intentionally lack boxes, so it is not suited for object detection training.
- IDs were assigned using the HotSpotter algorithm and visual verification.
- 2,056 combined names for 6,286 zebra sightings and 639 giraffe sightings.
- COCO format with train-only split; images resized to max dimension 3,000 pixels.
- Licensed under CDLA Permissive; citation requested for published use.

## Relevant Sections

### Overview

The dataset covers plains zebra (Equus quagga) and Masai giraffe (Giraffa tippelskirchi) sightings from a two-day photographic census in Nairobi National Park. It is intentionally challenging because many animals appear only once in the survey.

### Data format

Data is released in COCO .json format with flat image folders and annotations. Metadata includes axis-aligned bounding boxes, rotation (theta), viewpoint, species/category ID, source image ID, individual string ID name, and temporal ordering with anonymized photographer IDs.

### Local dataset structure (repo)

Current repository layout under `data/giraffezebraid/`:

```
data/giraffezebraid/
  gzgc.coco/
    annotations/
      instances_test2020.json
      instances_train2020.json
      instances_val2020.json
    images/
      train2020/
        *.jpg
  gzgc.coco.tar.gz
```

The repo listing shows images under `images/train2020/`; no other image split directories are listed alongside it.

### Citation, license, and contact

The dataset is published by Wild Me and released under the CDLA Permissive license. The site requests citation of Parham J, Crall J, Stewart C, Berger-Wolf T, Rubenstein DI. (2017) in the AAAI Spring Symposium-Technical Report. Contact: info@wildme.org.

### Download links

The dataset is available as a 10GB gzgc.coco.tar.gz file via GCP, Azure, and AWS mirrors.

## Connections

- **Related concepts**: none
- **Informs experiments**: none

## Raw Notes

- Only images containing zebras or giraffes are included.
- Some images have missing boxes; annotations are intended for ID, not detection.
