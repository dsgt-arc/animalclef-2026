# AnimalCLEF 2025 Writeups

This folder is the minimal local reference pack for prior-year AnimalCLEF methods.

Use it when a task depends on:

- prior competition winners and method patterns
- Salamander-specific preprocessing and local matching ideas
- open-set thresholding and calibration strategy
- deciding whether to prioritize global retrieval, local matching, learned fusion, or species-specific specialization

## Recommended Read Order

1. [animalclef-2025-overview.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-overview.md)
2. [animalclef-2025-databoom-1st-place.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-databoom-1st-place.md)
3. [animalclef-2025-databoom-1st-place-walkthrough.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-databoom-1st-place-walkthrough.md)
4. [animalclef-2025-webmaking-2nd-place.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-webmaking-2nd-place.md)
5. Then read the remaining notes based on the specific idea under discussion.

## Public Proceedings Notes Captured Here

| Place | Team | Local Note | Main Relevance |
|------|------|------------|----------------|
| Overview | AnimalCLEF 2025 organizers | [overview](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-overview.md) | leaderboard context, accepted writeups, open-set framing |
| 1st | DataBoom | [databoom](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-databoom-1st-place.md) | coarse-to-fine retrieval + multi-local fusion + segmentation-aware filtering |
| 2nd | webmaking | [webmaking](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-webmaking-2nd-place.md) | WildFusion + learned fusion + species-specific refinement |
| 7th | Tim Riggins | [tim-riggins](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-tim-riggins-7th-place.md) | efficient pairwise boosting over pretrained features |
| 34th | already mygo | [already-mygo](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-already-mygo-34th-place.md) | fine-tuned global backbone plus ALIKED and DISK locals |
| 44th | dongyeonkim10 | [dongyeonkim10](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-dongyeonkim10-44th-place.md) | species-specific preprocessing, salamander orientation normalization, TTA |
| 103rd | DS@GT LifeCLEF | [dsgt](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-dsgt-lifeclef-103rd-place.md) | domain-specific pretraining vs generic SSL, triplet refinement |

## What Matters Most For This Workspace

- Global-plus-local fusion was the dominant pattern among stronger teams.
- Open-set calibration and thresholding mattered as much as retrieval quality.
- The top teams appear complementary rather than identical; the overview reports a hypothetical combined score better than either alone.
- Salamander-specific cleanup, segmentation, and species-specialized handling appeared in multiple writeups.
- Learned fusion is a real prior, but it should be layered on top of a strong retrieval and local-matching base rather than used as a substitute for it.

## Current Use In This Repo

- For immediate ARI work, the most relevant carryovers are:
  - DataBoom for shortlist plus local matching structure
  - webmaking for learned fusion and species specialization
  - dongyeonkim10 for Salamander preprocessing, orientation, and TTA
  - Tim Riggins for pairwise boosted fusion as a lightweight baseline idea
