# Reference: LoFTR Tensor Output Contract in wildlife-tools and Kornia

**Source**:
- https://github.com/WildlifeDatasets/wildlife-tools
- https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/features/memory.py
- https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/similarity/pairwise/loftr.py
- https://kornia.readthedocs.io/en/stable/feature.html
**Date Captured**: 2026-03-17
**Type**: documentation / source review
**Why It Matters Here**: The Salamander WildFusion-style ladder includes `wt_loftr`, but this repo's detector-style explicit-score path originally assumed all wildlife-tools channels expose per-image keypoint dictionaries. LoFTR does not.

## Summary

The reviewed wildlife-tools LoFTR path is detector-free and tensor-backed. `DataToMemory` loads transformed images directly into a `FeatureDataset`, and `MatchLOFTR` then runs LoFTR on image pairs and returns matched keypoints plus confidence scores. Kornia's LoFTR documentation follows the same contract: the model output is correspondence keypoints and confidence, not a per-image detector feature set with a stable `keypoints` count.

That means detector-style `match_ratio = matches / min(num_features_a, num_features_b)` is not natively defined for the LoFTR payload in the same way it is for `SIFT`, `DISK`, `ALIKED`, or `SuperPoint`. In this workspace, the safe behavior is to treat tensor-backed LoFTR channels as raw match-count channels when `match_ratio` is requested, rather than trying to infer a fake feature count from image tensors.

## Key Takeaways

- wildlife-tools `DataToMemory` stores image tensors for LoFTR, not keypoint dictionaries.
- wildlife-tools `MatchLOFTR` returns matched `kpts0`, `kpts1`, and `scores` for each pair.
- Kornia LoFTR also documents outputs as `keypoints0`, `keypoints1`, and `confidence`.
- Detector-style feature-count normalization should remain limited to channels that actually expose detector keypoints per image.
- In this repo, `wt_loftr` should fall back to raw match counts under `match_ratio` mode unless a principled LoFTR-specific denominator is introduced later.

## Evidence Or Claims Worth Testing

- LoFTR can still be compared in pairbench and single-channel ARI discovery, but its score semantics differ from detector-based channels under `match_ratio`.
- If LoFTR looks strong enough to keep, later work could test a LoFTR-specific normalization based on coarse-grid density or calibrated score distributions rather than detector keypoint counts.

## Connections

- Related code: [wildlife_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/wildlife_backend.py)
- Related experiments: [005-salamander-a0-pairbench-screen](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen), [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder)

## Action For This Workspace

- Default to adopt / test / ignore: adopt.
- Concrete follow-up: allow `wt_loftr` to execute under the existing raw-A0 ladder by falling back to raw match counts whenever detector-style feature counts are unavailable.

## Confidence And Limits

- Confidence: high
- Main limitation: this source review explains the data contract, not whether LoFTR improves ARI on SalamanderID2025.

## Raw Notes

- The original crash came from assuming every wildlife-tools feature payload had a `.get("keypoints")` interface.
- The deeper semantic issue was that even a crash-free tensor path would not have produced a principled detector-style denominator for `match_ratio`.
