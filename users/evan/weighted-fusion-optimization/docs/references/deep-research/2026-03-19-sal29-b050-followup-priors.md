# Reference: AnimalCLEF 2026 and 2025 Winner Priors for the SAL-29 B50 Follow-Up

**Source**:
- https://www.imageclef.org/AnimalCLEF2026
- https://ceur-ws.org/Vol-4038/paper_231.pdf
- https://ceur-ws.org/Vol-4038/paper_251.pdf
- https://ceur-ws.org/Vol-4038/paper_253.pdf
**Date Captured**: 2026-03-19
**Type**: deep-research
**Why It Matters Here**: These sources give the strongest public priors for whether a fast `b=50` scout, calibrated fusion, and geometry ablations are the right next move after `SAL-27`.

## Summary

The official AnimalCLEF 2026 task page frames the competition as ARI-first identity discovery by clustering, not open-set classification, which matches this workspace's evaluation priority. The 2025 overview paper says the strongest public pattern was hybrid global-local fusion plus calibration, and the top-2 writeups explain how that was operationalized: the winner used a `B=50` candidate shortlist with weighted local aggregation and salamander-specific segmentation, while the runner-up used WildFusion, isotonic calibration, species-specific thresholds, and a later meta-ensemble layer. Taken together, these sources support using a fast shortlist budget as a scout, but they also say calibration and species-specific handling remain essential.

## Key Takeaways

- The official 2026 task is clustering with ARI as the evaluation metric, so local decisions in this workspace should still be made ARI-first rather than by open-set novelty metrics alone.
- The 2025 overview says global-local fusion is now the public baseline and that calibration is essential for balancing known versus unknown handling.
- The 2025 winning writeup reports a `B=50` candidate shortlist and shows that weighted local fusion plus salamander segmentation improved their score step by step.
- The 2025 runner-up shows a different but compatible prior: calibrated WildFusion, species-specific thresholds, and a later learned/meta layer can all add value once the base retrieval and local stack are stable.
- None of the public winners provide evidence that a suspicious local channel weight should be trusted without ablation. They argue for selective fusion, not blind acceptance of any single learned coefficient.

## Evidence Or Claims Worth Testing

- A fast scout should reduce the local shortlist budget first, not necessarily the retrieval graph density. In this repo that means testing `k=300, b=50`, not only `k=50, b=50`.
- If `SAL-27` was being propped up by a conservative score-shaping geometry channel, removing `spot_constellation` or all geometry should hold or improve ARI once the agglo threshold grid is expanded.
- A reduced but still diverse calibration subset should be enough for a fast scout if it preserves identity coverage. In this repo, `calib_max_total` around `300` should be a safer first cut than dropping immediately to very small calibration pools.
- Learned or isotonic calibration is worth revisiting only after the branch stops hitting the agglo threshold ceiling and the geometry question is resolved.

## Connections

- Related experiments:
  - [experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted)
  - [experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup)
  - [experiments/07-fusion/007-salamander-a0-b050-threshold-modernization](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization)
- Related working-knowledge entries:
  - [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test
- Concrete follow-up: Use `SAL-29` as a fast fold-0 scout with `k=300, b=50`, `calib_max_total=300`, an expanded agglo threshold grid, and explicit geometry ablations before spending grouped-CV budget on the `SAL-27` branch.

## Confidence And Limits

- Confidence: medium
- Main limitation: the public 2025 papers optimize open-set identification rather than the exact 2026 clustering pipeline used in this workspace, so the value is architectural and procedural prior rather than direct metric transfer.

## Raw Notes

- Official 2026 task page:
  - ARI is the evaluation metric for clustering.
  - The public page currently describes two species, loggerhead sea turtles and Texas horned lizards.
  - This differs from the broader internal workspace benchmark mix, so repo-local Salamander work should treat the official page as a task-framing source, not as a one-to-one dataset manifest.
- 2025 overview:
  - highlights global-local fusion and calibration as the main public pattern.
  - explicitly notes that segmentation mattered for some salamander photos.
- 2025 first place:
  - reports `B = 50`.
  - improvements came from stronger embedder, more local matchers, salamander segmentation, adding the embedder into local matchers, and optimized fusion weights.
- 2025 second place:
  - strong gains came from per-species thresholds, WildFusion, and later meta-ensemble stacking.
  - reports that calibrating five matchers on validation took `3h` on one A100, which is a useful reminder that calibration quality is not free.
