# AnimalCLEF26 @ CVPR & CLEF
### Discovery and Re-Identification of Individual Animals

> **Competition page:** [Kaggle – AnimalCLEF26](https://www.kaggle.com/competitions/animalclef-2026)
> **Workshop:** [FGVC13 @ CVPR 2026](https://sites.google.com/view/fgvc13) · [LifeCLEF 2026 @ CLEF](https://www.imageclef.org/LifeCLEF2026)

---

## Overview

AnimalCLEF26 targets **lookup + discovery** in a realistic, multi-species setting: match test images to a known identity database where possible, and group the remainder into new individuals that must be discovered. Many test individuals are not present in training, making this an open-world re-identification challenge.

**Species in scope:**

| Split | Species |
|---|---|
| Train / Database | 🐆 *Lynx lynx* · 🦎 *Salamandra salamandra* · 🐢 *Caretta caretta* |
| Test (additional) | 🐉 *Phrynosoma cornutum* (Texas Horned Lizard) |

Submissions are evaluated with the **Adjusted Rand Index (ARI)**, which penalizes both over-clustering (splitting one individual into multiple groups) and under-clustering (merging different individuals into the same group).

---

## Timeline

| Date | Milestone |
|---|---|
| December 2025 | Registration opens (**required per team**) |
| 4 Feb 2026 | Competition start |
| **30 April 2026** | **Competition deadline** |
| 28 May 2026 | Working note paper deadline (CEUR-WS) |
| 30 June 2026 | Paper acceptance notifications |
| 6 July 2026 | Camera-ready deadline |
| 21–24 Sept 2026 | CLEF 2026 – Jena, Germany |

*All deadlines at 11:59 PM CET. CVPR 2026 takes place June 3–7 in Denver, USA.*

---

## Dataset

### File Structure

```
images/
  {LynxID2025, SalamanderID2025, SeaTurtleID2022, TexasHornedLizards}/
    train/   ← labelled reference images
    test/    ← unlabelled images to cluster
metadata.csv
sample_submission.csv
```

**Size:** ~2.17 GB · 15,485 files (jpg/jpeg/csv)

### Metadata Columns

| Column | Description |
|---|---|
| `image_id` | Internal image identifier |
| `identity` | Individual identity (train set only) |
| `path` | Relative image path |
| `date` | Date image was taken (may be missing) |
| `orientation` | Body part orientation (may be missing) |
| `species` | Species label |
| `split` | `train` or `test` |
| `dataset` | Source dataset name |

### Loading via WildlifeDatasets

```python
from wildlife_datasets.datasets import AnimalCLEF2026

dataset = AnimalCLEF2026(root)
df = dataset.metadata
```

**External resources:**
- [WildlifeDatasets](https://github.com/WildlifeDatasets/wildlife-datasets) — toolkit + `AnimalCLEF2026` loader
- [WildlifeReID-10k](https://arxiv.org/abs/2406.09211) — 10k identities, ~140k images for pre-training
- [MegaDescriptor](https://github.com/WildlifeDatasets/wildlife-tools) — provided pre-trained feature extractor

---

## Species Overview

*Generated from local challenge files on 2026-02-20.*

### Summary Table

| Dataset | Species | Train imgs | Test imgs | Total | Train identities | Imgs/identity (mean, median, range) | Date annot. | Orient. annot. |
|---|---|---:|---:|---:|---:|---|---|---|
| LynxID2025 | 🐆 lynx | 2,957 | 946 | 3,903 | 77 | 38.4, 17.0, 1–353 | 0% | 100% |
| SalamanderID2025 | 🦎 salamander | 1,388 | 689 | 2,077 | 587 | 2.36, 1.0, 1–12 | 99.8% | 100% |
| SeaTurtleID2022 | 🐢 loggerhead turtle | 8,729 | 500 | 9,229 | 438 | 19.93, 13.0, 1–190 | 100% | 92.4% |
| TexasHornedLizards | 🐉 Texas horned lizard | 0 | 274 | 274 | 0 | n/a | 0% | 0% |

---

### 🐆 LynxID2025

- **Origin:** LynxID2025 subset (carried over from AnimalCLEF 2025)
- **Images:** 3,903 total — 2,957 train / 946 test
- **Identities:** 77 unique train identities; mean 38.4 images/identity, median 17.0, range 1–353
- **Date annotation:** none (0/3,903)
- **Orientation:** fully annotated — `left` 1,676 · `right` 1,615 · `unknown` 245 · `front` 200 · `back` 167

### 🦎 SalamanderID2025

- **Origin:** SalamanderID2025 subset (carried over from AnimalCLEF 2025)
- **Images:** 2,077 total — 1,388 train / 689 test
- **Identities:** 587 unique train identities; mean 2.36 images/identity, median 1.0, range 1–12 — very sparse
- **Date annotation:** 99.8% coverage; range 2017-05-08 to 2024-12-22
- **Orientation:** `top` 1,175 · `right` 896 · `bottom` 3 · `left` 3
- **Note:** Train rows have `species = NA` in metadata; test rows carry `species = salamander`.

### 🐢 SeaTurtleID2022

- **Origin:** SeaTurtleID2022 subset (carried over from AnimalCLEF 2025)
- **Images:** 9,229 total — 8,729 train / 500 test — largest subset by volume
- **Identities:** 438 unique train identities; mean 19.93 images/identity, median 13.0, range 1–190
- **Date annotation:** 100% coverage; range 2010-07-02 to 2024-06-30
- **Orientation:** `left` 2,552 · `right` 2,144 · `topright` 1,490 · `topleft` 1,354 · `top` 834 · `NA` 703 · `front` 118 · `down` 34
- **Note:** Orientation is missing for all test rows and a small fraction of train rows.

### 🐉 TexasHornedLizards

- **Origin:** New in AnimalCLEF 2026
- **Images:** 274 total — 0 train / 274 test — **test-only, no labeled reference set**
- **Identities:** 0 train identities; no supervised calibration possible
- **Date annotation:** none
- **Orientation:** all `NA`
- **Note:** Requires fully unsupervised or transfer-based handling.

---

## Practical Modeling Implications

| Dataset | Key Challenge |
|---|---|
| TexasHornedLizards | No train IDs — must rely on zero-shot transfer or unsupervised clustering |
| SalamanderID2025 | Extremely sparse identities (many singletons) — pair mining and metric calibration are fragile |
| SeaTurtleID2022 | Dominant source of labeled pairs; strong date coverage enables temporal reasoning |
| LynxID2025 | No date metadata; orientation labels are reliable and useful for view-specific retrieval |

---

## Submission Format

CSV with two columns. The `image_id` values and order must match `sample_submission.csv` exactly.

```
image_id,cluster
3,cluster_LynxID2025_71
5,cluster_LynxID2025_0
12,cluster_LynxID2025_72
```

**Cluster name patterns** (species-specific prefix required):

| Species | Pattern |
|---|---|
| Lynx | `cluster_LynxID2025_???` |
| Salamander | `cluster_SalamanderID2025_???` |
| Sea Turtle | `cluster_SeaTurtleID2022_???` |
| Texas Horned Lizard | `cluster_TexasHornedLizards_???` |

`???` can be any identifier; images sharing a cluster name are predicted to be the same individual.

---

## Useful Links

- [Competition overview](https://www.kaggle.com/competitions/animalclef-2026)
- [WildlifeDatasets GitHub](https://github.com/WildlifeDatasets/wildlife-datasets)
- [WildlifeReID-10k paper (arXiv)](https://arxiv.org/abs/2406.09211)
- [SeaTurtleID2022 paper (WACV 2024)](https://openaccess.thecvf.com/content/WACV2024/html/Adam_SeaTurtleID2022_A_Long-Span_Dataset_for_Reliable_Sea_Turtle_Re-Identification_WACV_2024_paper.html)
- [Texas Horned Lizard paper (Ecology & Evolution)](https://doi.org/10.1002/ece3.71167)
- [FGVC13 Workshop](https://sites.google.com/view/fgvc13)
- [CLEF 2026](https://clef2026.clef-initiative.eu/)

---

## Citation

```bibtex
@inproceedings{adam2024seaturtleid2022,
  title={SeaTurtleID2022: A long-span dataset for reliable sea turtle re-identification},
  author={Adam, Luk{\'a}{\v{s}} and {\v{C}}erm{\'a}k, Vojt{\v{e}}ch and Papafitsoros, Kostas and Picek, Lukas},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={7146--7156},
  year={2024}
}

@article{biffi2025identification,
  title={Identification of individual Texas Horned Lizards (Phrynosoma cornutum) using genotypes and ventral spot patterns},
  author={Biffi, Daniella and Tucker, Mary R and Ackel, Alexis and Williams, Dean A},
  journal={Ecology and Evolution},
  volume={15},
  number={3},
  pages={e71167},
  year={2025},
  publisher={Wiley Online Library}
}

@inproceedings{vcermak2024wildlifedatasets,
  title={WildlifeDatasets: An open-source toolkit for animal re-identification},
  author={{\v{C}}erm{\'a}k, Vojt{\v{e}}ch and Picek, Lukas and Adam, Luk{\'a}{\v{s}} and Papafitsoros, Kostas},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={5953--5963},
  year={2024}
}

@article{adam2024wildlifereid,
  title={WildlifeReID-10k: Wildlife re-identification dataset with 10k individual animals},
  author={Adam, Luk{\'a}{\v{s}} and {\v{C}}erm{\'a}k, Vojt{\v{e}}ch and Papafitsoros, Kostas and Picek, Lukas},
  journal={arXiv preprint arXiv:2406.09211},
  year={2024}
}
```
