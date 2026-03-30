# Deep Research: Salamander Upstream Retrieval Plan

**Date**: 2026-03-15
**Scope**: Salamander retrieval-side work on the current reviewed best stack
**Decision target**: what to run before more fusion or clustering tuning

## Executive View

Current evidence points to upstream retrieval as the best place to spend the next Salamander iteration budget.

- Public AnimalCLEF and WildFusion evidence says the main gains usually come from stronger retrieval and local matching before backend graph-to-cluster changes.
- The current workspace best Salamander stack is strong enough that older graph experiments are no longer authoritative; they only define plausible ranges.
- The right next retrieval tests are:
  - `SAL-05`: small multiview global retrieval sweep
  - `SAL-06`: shortlist graph / k-reciprocal rerank sweep

## Sources Reviewed

- [DataBoom 1st place note](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-databoom-1st-place.md)
- [webmaking 2nd place note](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-webmaking-2nd-place.md)
- [k-reciprocal rerank](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/re-ranking-person-re-identification-with-k-reciprocal-encoding.md)
- [retrieval TTA](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/learning-test-time-augmentation-for-content-based-image-retrieval.md)
- [WildFusion](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/wildfusion-individual-animal-identification-with-calibrated-similarity-fusion.md)
- [matcher/descriptors plan](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/deep-research/2026-03-15-matcher-descriptor-ari-maximization-plan.md)

## What Seems Most Likely To Work

### 1. Improve which candidates reach local matching

This is the cleanest bottleneck to test because ALIKED can only score the pairs the shortlist gives it. If same-ID neighbors are missing, no later fusion or clustering step can recover them.

Practical implication:

- first test global multiview retrieval around the best known single Salamander view
- then test shortlist graph / rerank settings around the exact current control

### 2. Treat reranking as incremental, not magical

k-reciprocal reranking has strong prior evidence and is already implemented, but it is best used as a small refinement around a good baseline. It should not be treated as a reason to skip better views or a stronger local operating point.

Practical implication:

- compare rerank directly against the exact current control
- include only one higher-`k1` challenger unless the first result is genuinely promising

### 3. Keep clustering downstream for now

Public AnimalCLEF evidence and local workspace state both suggest clustering should be tuned after the strongest current similarity matrix is known. With `SAL-08` still running, clustering is more likely to be a stale optimization target than retrieval.

## Experiment Design Decisions

### `SAL-05`

Use only the views that already have local evidence behind them:

- control: `sam3_masked_rgb_square_pad`
- add raw full-frame
- add masked direct resize
- add masked full-frame square-pad
- include one restrained three-view average pool

Why this is enough:

- it covers context recovery, crop looseness, and masked-full-frame context
- it compares `average` versus `max` where that decision actually matters
- it avoids a large search before there is evidence multiview helps

### `SAL-06`

Anchor the matrix to the current reviewed control:

- exact control
- exact mutual toggle
- exact `b` reduction
- moderate and larger `k` increases
- one larger `b` at higher `k`
- rerank on control and one deeper-`k` variant
- one higher-`k1` rerank sensitivity check

Why this is enough:

- it disentangles graph depth from local shortlist size
- it checks whether Salamander still prefers non-mutual neighborhoods
- it tests rerank where it has the best chance to matter without exploding the grid

## Recommendation

If you want the strongest next upstream answer and then move on:

1. Run `SAL-05` discovery.
2. Run `SAL-06` discovery.
3. Review both with ARI first.
4. Confirm only the control plus the top one or two challengers from each with 5-fold CV.
5. After that, decide whether retrieval is still the bottleneck before touching fusion or clustering.

## Limits

- `SAL-08` can still move the local operating point, so the top `SAL-05` or `SAL-06` winners may need a small replay later.
- These notes prioritize current-stack decision value over exhaustive retrieval research coverage.
