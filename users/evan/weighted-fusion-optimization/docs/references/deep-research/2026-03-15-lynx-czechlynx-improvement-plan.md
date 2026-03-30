# Deep Research: How To Use Full CzechLynx To Improve The Lynx Branch

**Date**: 2026-03-15
**Scope**: LynxID2025 and external-data strategy for this workspace
**Decision target**: what to do with the full CzechLynx dataset before spending time on new backbones or heavy specialist code

## Executive View

If the goal is to improve the internal Lynx branch, the full CzechLynx dataset is the highest-value external source currently available.

- It is not just adjacent domain data. The AnimalCLEF 2025 overview says the challenge lynx data came from CzechLynx.
- The dataset includes exactly the kinds of supervision the current Lynx branch lacks: identity labels at larger scale, instance masks, and 20-point skeletons.
- The best first use is not a frozen-head classifier experiment. The best first use is species-specific adaptation of the current strongest Lynx backbone, plus foreground-aware and pose-aware variants built from the extra annotations.

If the goal is strictly the public AnimalCLEF 2026 leaderboard, CzechLynx is a weaker direct lever because the official public task is Sea Turtle plus Texas horned lizards. It is still competition-legal as external data, but its main value there is method transfer, not same-species supervision.

## Sources Reviewed

- [AnimalCLEF 2026 task page](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2026/animalclef-2026-task-page.md)
- [AnimalCLEF 2025 overview](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-overview.md)
- [webmaking 2nd place](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-webmaking-2nd-place.md)
- [CzechLynx dataset note](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/lynx/czechlynx-dataset.md)
- [foreground/background modeling note](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/lynx/animal-identification-foreground-background-modeling.md)
- [MiewID-msv3 note](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animal-reid-general/miewid-msv3.md)
- [DINOv3 note](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animal-reid-general/dinov3.md)

## What Seems Most Likely To Work

### 1. Fine-tune Miew on full CzechLynx identities

This is the highest-confidence first external-data experiment.

Why:

- Current workspace evidence says raw Miew is the best reviewed Lynx baseline.
- Miew is already a multispecies re-identification model with ArcFace-style metric training, so the question is not "should we make it metric-aware?" but "does Lynx-specific adaptation help?"
- The Miew paper explicitly positions the model as a strong zero-shot prior that can also be fine-tuned to new species.

Practical implication:

- Start from `miewid-msv3`, not from MegaDescriptor or DINOv3.
- Fine-tune the embedding model itself, not just a shallow classifier head.
- Judge the fine-tuned model first in `embed-only` and pairwise retrieval terms before wiring it into a full clustering stack.

### 2. Use CzechLynx masks for dual-view training and inference

The masks are valuable, but the right lesson is not "remove all background."

Why:

- Current workspace evidence says background suppression helps the weaker MegaDescriptor Lynx branch, but raw Miew is still the strongest reviewed single global baseline.
- The foreground/background modeling paper argues for independent modeling of foreground and background rather than assuming only one stream should survive.

Practical implication:

- Compare `raw`, `crop_black` or masked foreground, and `raw + foreground` fusion.
- The best first masked experiment is likely dual-view Miew rather than a full replacement of raw RGB.
- If a fine-tuned Miew model exists, train it on both raw and foreground-focused views instead of making a single hard preprocessing choice too early.

### 3. Use skeletons for pose-aware local evidence before full canonicalization

The 20-point skeleton labels make pose-aware work credible, but this should stay lightweight at first.

Why:

- CzechLynx explicitly treats pose as core supervision.
- Current workspace evidence does not yet show that heavy geometric preprocessing is the next bottleneck.

Practical implication:

- First use skeletons to derive simple side-aware or flank-aware crops and view tags.
- Feed those tags into local matching or pairwise fusion.
- Defer heavy canonicalization or pose-generation work until cheaper view-aware variants are exhausted.

### 4. Train a Lynx pair scorer, not only a Lynx embedding

The full CzechLynx labels are also useful for pair supervision.

Why:

- The current pipeline ultimately builds a graph from pairwise scores.
- webmaking's public 2025 result improved further after adding a learned meta-model on top of strong embeddings.

Practical implication:

- Build positive and negative pairs from CzechLynx.
- Train a lightweight scorer over global similarity, local similarity, view compatibility, and maybe mask-overlap or pose features.
- Use this only after the base retrieval stack is strong enough that the scorer is not trying to rescue a bad shortlist.

### 5. Treat synthetic CzechLynx-style data as a late regularizer

Why:

- The CzechLynx release makes synthetic variation part of the dataset story, but that does not mean synthetic data is the first practical gain.
- Real identities, masks, and skeletons are cleaner and lower-risk signals.

Practical implication:

- Use synthetic images only after real-data fine-tuning and dual-view tests are understood.
- Best use case: regularize pose or background diversity, not replace real supervision.

## What I Would Run In This Repo

### First

- Finish [002-lynx-miew-cropblack-local-bakeoff](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff).
- This is still the cheapest way to answer whether Lynx gains next from local verification and whether foreground handling belongs on the stronger Miew branch.

### Second

- Run a small Miew-only dual-view global experiment:
  - raw
  - `crop_black` or masked foreground
  - raw + foreground fusion

Why this next:

- It uses current workspace evidence and the foreground/background paper cleanly.
- It is much cheaper than full fine-tuning and easier to interpret.

### Third

- Fine-tune Miew on full CzechLynx identities.
- Start with an `embed-only` challenger, then add it to the existing Lynx pipeline only if retrieval and pair-benchmark evidence move.

### Fourth

- Test `Miew + Mega` or learned pairwise fusion on Lynx.
- This is the most direct transfer from webmaking's successful public recipe without jumping all the way to a specialist ArcFace stack.

## What I Would Not Do First

- Do not start with a frozen-backbone ArcFace head only.
  - Miew is already trained with ArcFace-style metric learning; a shallow head alone is unlikely to be the best use of CzechLynx.
- Do not replace the Lynx branch with DINOv3 first.
  - DINOv3 is interesting, but it lacks the animal re-identification evidence that Miew and Mega already have.
- Do not spend the first external-data cycle on synthetic data or heavy pose pipelines.
  - Real masks, real IDs, and simple dual-view experiments are higher-confidence.

## Recommendation

If you want the strongest practical sequence:

1. Finish `LYNX-01`.
2. Run `Miew raw` vs `Miew foreground` vs `Miew raw+foreground`.
3. Fine-tune `MiewID-msv3` on full CzechLynx identities.
4. Only after that, test learned fusion or a more specialized Lynx pair scorer.
5. Treat ArcFace as a fine-tuning recipe inside step 3, not as the first standalone idea.

## Limits

- This is a strategy note, not working knowledge. None of the external-data ideas above are promoted claims until they are supported by reviewed run artifacts.
- CzechLynx is directly relevant to the internal Lynx branch, but only indirectly relevant to the public 2026 leaderboard because the official public task does not score Lynx.
