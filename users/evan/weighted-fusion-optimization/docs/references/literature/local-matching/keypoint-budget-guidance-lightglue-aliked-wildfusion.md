# Reference: Keypoint Budget Guidance for LightGlue + ALIKED + WildFusion

**Source**:
- https://github.com/cvg/LightGlue
- https://github.com/Shiaoming/ALIKED
- https://arxiv.org/abs/2408.12934
- https://github.com/veichta/IMC-2023
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: `experiments/05-local-matching/001-salamander-aliked-operating-point` found `448/1536` as the best Salamander fold-0 ALIKED operating point so far, and the next decision is whether to push `local_max_kp` higher or pivot to descriptor diversity and fusion.

## Summary

The official LightGlue README says maximum matching accuracy comes from using all keypoints with adaptive pruning disabled, but it also makes clear that runtime behavior changes materially with keypoint count and hardware. The official ALIKED repo exposes keypoint caps up to `5000` and multiple model variants, which shows that higher budgets are technically possible but not automatically optimal. WildFusion argues that the large gains come from calibrated fusion of complementary global and local signals, and the IMC-2023 LightGlue solution shows the same practical pattern: ensembles of complementary local families produced the largest gains, while ALIKED itself was capped at `2048` because of runtime.

## Key Takeaways

- LightGlue officially treats `512`, `1024`, `2048`, and `4096` as the first benchmark ladder, so `1536` is not an endpoint by principle.
- LightGlue's own docs say the default settings are the speed/accuracy compromise; the max-accuracy recipe is "all keypoints" plus disabled adaptive pruning.
- That guidance must be adjusted for this workspace because the current wildlife-tools wrapper already disables `depth_confidence` and `width_confidence`, so higher `local_max_kp` here buys more raw compute than in the default adaptive setup.
- ALIKED supports much larger detector limits and a rotation-augmented `aliked-n16rot` variant, which means the current repo only exposes part of ALIKED's operating-point space.
- WildFusion and the IMC-2023 LightGlue solution both support the same strategic lesson: after a good single-channel operating point is found, the bigger gains usually come from complementary matcher families, calibration, and shortlisting, not from pushing one detector-descriptor family indefinitely.
- The IMC-2023 solution is a useful practical bound: it explicitly capped ALIKED at `2048` for runtime, used `5000` for DISK, and reported that ensembles gave the biggest score gains while SIFT added cheap rotation robustness.

## Evidence Or Claims Worth Testing

- For Salamander, the next high-value test is a narrow `local_resize_long_edge=448` sweep over `local_max_kp in {1536, 2048, 3072}` rather than a fresh two-dimensional matrix.
- `4096+` keypoints should be treated as finalist-only territory unless `2048` and `3072` still improve mean CV ARI and preserve pairwise precision.
- If the ARI gain from `2048` is small, the better next spend is likely `wt_disk_lg`, `wt_sift_lg`, or calibrated multi-channel fusion rather than more ALIKED points.
- If rotation variance is still a bottleneck, SIFT or a rotation-aware ALIKED variant is a stronger next hypothesis than simply increasing ALIKED keypoint count.

## Connections

- Related experiments: [experiments/05-local-matching/001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point), [experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)
- Related source notes: [docs/references/literature/local-matching/lightglue.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/local-matching/lightglue.md), [docs/references/literature/local-matching/aliked.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/local-matching/aliked.md), [docs/references/literature/retrieval/wildfusion-individual-animal-identification-with-calibrated-similarity-fusion.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/wildfusion-individual-animal-identification-with-calibrated-similarity-fusion.md)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: after `SAL-08` CV, run a `448`-fixed finalist check at `1536`, `2048`, and `3072`, then stop unless one of the higher budgets shows a real CV gain. If the curve flattens, move budget into descriptor diversity or expose LightGlue adaptive controls instead of pushing ALIKED to `4096+`.

## Confidence And Limits

- Confidence: medium-high
- Main limitation: these sources are about matching and identification quality, not Salamander clustering ARI under this exact AnimalCLEF pipeline.

## Raw Notes

- Local repo context changes the recommendation materially:
  - wildlife-tools extractors currently default to `force_num_keypoints=True`
  - wildlife-tools `MatchLightGlue` currently sets `depth_confidence=-1` and `width_confidence=-1`
- That means "try more keypoints" in this workspace is closer to a max-accuracy, no-adaptivity LightGlue regime than to the default adaptive LightGlue README setup.
