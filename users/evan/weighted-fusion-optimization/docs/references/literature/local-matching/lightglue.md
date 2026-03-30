# Reference: LightGlue

**Source**:
- https://github.com/cvg/LightGlue
- https://arxiv.org/abs/2306.13643
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: This repo uses LightGlue-backed wildlife-tools channels for `wt_superpoint_lg`, `wt_aliked_lg`, `wt_disk_lg`, and `wt_sift_lg`, so LightGlue's own guidance is directly relevant to keypoint-budget and runtime decisions.

## Summary

LightGlue is the learned matcher behind most of the wildlife-tools local channels used in this workspace. The official README emphasizes adaptive depth and width pruning, support for `SuperPoint`, `DISK`, `ALIKED`, and `SIFT`, and a strong speed/accuracy tradeoff that depends heavily on keypoint count and hardware. For this repo, the practical lesson is that "more keypoints" is not a free win: accuracy can improve, but pruning overhead, compilation behavior, and pair throughput all shift with the keypoint budget.

## Key Takeaways

- LightGlue supports the exact local-feature families this repo already exposes through wildlife-tools: `SuperPoint`, `DISK`, `ALIKED`, and `SIFT`.
- The docs use `2048` keypoints in the basic examples, which makes `1024` in this repo a reasonable starting point but not a defensible final answer.
- The official speed-oriented example uses `1024` keypoints; the official accuracy-oriented guidance says to use all keypoints and disable adaptive pruning.
- FlashAttention and `torch.compile` materially affect throughput. The README notes a behavior change around `1536` keypoints on current GPUs because pruning overhead can outweigh its benefits below that region.
- The official benchmark range is `512`, `1024`, `2048`, and `4096` keypoints, which gives a strong prior for the first sweep ladder here.

## Evidence Or Claims Worth Testing

- Wildlife-tools channels in this repo should be swept first at `512`, `768`, `1024`, `1536`, and `2048` keypoints, with `3072` or `4096` reserved for finalists only.
- If the current GPU is mostly operating below `1536` keypoints, local benchmarking should verify whether LightGlue pruning is helping or just adding overhead.
- `match_ratio` may become more stable than raw match counts at higher keypoint budgets because count inflation can be easy to buy with more detections.

## Connections

- Related experiments: [experiments/05-local-matching/001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: use pair-benchmark first to prune channels, then run species-level operating-point sweeps over `local_max_kp`, `local_resize_long_edge`, and `match_score_mode`.

## Confidence And Limits

- Confidence: high
- Main limitation: the README gives general image-matching guidance, not wildlife-specific ARI results.

## Raw Notes

- The repo currently does not expose LightGlue's `depth_confidence`, `width_confidence`, or `filter_threshold` directly in config.
- If the search saturates on `local_max_kp` and `local_resize_long_edge`, exposing those matcher-level knobs could become a second-stage code task.

