# AnimalCLEF 2026 Species Overview

Generated from local challenge files on 2026-02-20.

## Per-Species Table

| Dataset | Species label in metadata | Train images | Test images | Total images | Labeled train identities | Train images / identity (mean, median, min-max) | Date annotation | Orientation annotation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LynxID2025 | lynx | 2,957 | 946 | 3,903 | 77 | 38.40, 17.0, 1-353 | 0/3,903 (0.0%) | 3,903/3,903 (100.0%) |
| SalamanderID2025 | salamander | 1,388 | 689 | 2,077 | 587 | 2.36, 1.0, 1-12 | 2,073/2,077 (99.8%) | 2,077/2,077 (100.0%) |
| SeaTurtleID2022 | loggerhead turtle | 8,729 | 500 | 9,229 | 438 | 19.93, 13.0, 1-190 | 9,229/9,229 (100.0%) | 8,526/9,229 (92.4%) |
| TexasHornedLizards | lizard (Texas horned lizard dataset) | 0 | 274 | 274 | 0 | n/a (no train labels) | 0/274 (0.0%) | 0/274 (0.0%) |

## Species Profiles

### LynxID2025

- **Subset origin:** LynxID2025 subset (from AnimalCLEF 2025)
- **Species label in metadata:** `lynx`
- **Images:** 3,903 total (2,957 train, 946 test)
- **Identity labels:** 2,957/2,957 non-null in train; 77 unique train identities
- **Train images per identity:** mean 38.40, median 17.0, range 1 to 353
- **Test identity labels:** 0/946 non-null (expected 0 in competition test)
- **Date annotation:** 0/3,903 non-null
- **Orientation labels:** `left`: 1,676, `right`: 1,615, `unknown`: 245, `front`: 200, `back`: 167
- **`species` column values:** `lynx`: 3,903

### SalamanderID2025

- **Subset origin:** SalamanderID2025 subset (from AnimalCLEF 2025)
- **Species label in metadata:** `salamander`
- **Images:** 2,077 total (1,388 train, 689 test)
- **Identity labels:** 1,388/1,388 non-null in train; 587 unique train identities
- **Train images per identity:** mean 2.36, median 1.0, range 1 to 12
- **Test identity labels:** 0/689 non-null (expected 0 in competition test)
- **Date annotation:** 2,073/2,077 non-null; parsed range 2017-05-08 to 2024-12-22
- **Orientation labels:** `top`: 1,175, `right`: 896, `bottom`: 3, `left`: 3
- **`species` column values:** `NA`: 1,388, `salamander`: 689
- **Note:** Train rows have missing `species` values (0/1,388 non-null), while test rows provide `species = salamander`.

### SeaTurtleID2022

- **Subset origin:** SeaTurtleID2022 subset (from AnimalCLEF 2025)
- **Species label in metadata:** `loggerhead turtle`
- **Images:** 9,229 total (8,729 train, 500 test)
- **Identity labels:** 8,729/8,729 non-null in train; 438 unique train identities
- **Train images per identity:** mean 19.93, median 13.0, range 1 to 190
- **Test identity labels:** 0/500 non-null (expected 0 in competition test)
- **Date annotation:** 9,229/9,229 non-null; parsed range 2010-07-02 to 2024-06-30
- **Orientation labels:** `left`: 2,552, `right`: 2,144, `topright`: 1,490, `topleft`: 1,354, `top`: 834, `NA`: 703, `front`: 118, `down`: 34
- **`species` column values:** `loggerhead turtle`: 9,229
- **Note:** Orientation is missing for all test rows and for a small fraction of train rows.

### TexasHornedLizards

- **Subset origin:** TexasHornedLizards subset (new in AnimalCLEF 2026)
- **Species label in metadata:** `lizard (Texas horned lizard dataset)`
- **Images:** 274 total (0 train, 274 test)
- **Identity labels:** 0/0 non-null in train; 0 unique train identities
- **Test identity labels:** 0/274 non-null (expected 0 in competition test)
- **Date annotation:** 0/274 non-null
- **Orientation labels:** `NA`: 274
- **`species` column values:** `lizard`: 274
- **Note:** This subset is test-only in local metadata; no labeled train identities are provided for supervised calibration.

## Practical Modeling Implications

- `TexasHornedLizards` requires unsupervised or transfer-based handling because local metadata has no train split with IDs.
- `SalamanderID2025` is identity-sparse (many one-image identities in train), so pair mining and calibration can be fragile.
- `SeaTurtleID2022` has the largest volume and strongest date coverage, making it the dominant source of labeled training pairs.
- `LynxID2025` has no date metadata but strong orientation labels and moderate identity density.

