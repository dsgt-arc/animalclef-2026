# Results: 006-keypoint-sweep

**Date Completed**: 2026-02-21
**Author**: evan

## Summary

No. Increasing keypoint budgets did not improve salamander clustering in this sweep; the baseline setting (`1024/2048`) remained best on ARI and pairwise metrics.

**Verdict**: rejected

## Sweep Table

| Setting | local_max_kp | kornia_max_kp | Runtime (s) | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | Notes |
|---------|---------------|---------------|-------------|-----|-------------|------------------|------------|-----------|-------------|-------|
| kp1024-k2048-baseline | 1024 | 2048 | 1103 | 0.3974 | 0.3978 | 0.2571 | 0.8653 | 613 | 560 | best overall quality |
| kp1536-k3072-mid | 1536 | 3072 | 1257 | 0.3708 | 0.3712 | 0.2393 | 0.8589 | 604 | 544 | slower and lower quality |
| kp2048-k4096-high | 2048 | 4096 | 1134 | 0.3606 | 0.3610 | 0.2250 | 0.8592 | 609 | 548 | worst ARI/recall |
| kp1024-k4096-korniahigh | 1024 | 4096 | 928 | 0.3760 | 0.3764 | 0.2393 | 0.8611 | 611 | 557 | better than full-high, below baseline |

## Analysis

The expected "more keypoints -> better recall" trend did not appear. All higher-budget variants underperformed the baseline on ARI and pairwise recall.

Two things look amiss and worth follow-up:

- Settings with larger keypoint budgets produced different retrieval pair volumes despite identical retrieval config (`k=200, b=50`), suggesting run sensitivity in upstream global/calibration behavior.
- Quality changed more than runtime in ways that are not monotonic with keypoint count, which suggests optimization/calibration instability rather than a pure local-feature-capacity effect.

Recommendation:

- Keep `local_max_kp=1024`, `kornia_max_kp=2048` as the default for now.
- Re-test keypoint scaling after stabilizing retrieval/calibration (e.g., fixed retrieval default from `005`, multi-seed repeats).

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/006-keypoint-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/006-keypoint-sweep/artifacts/*` |
| Job IDs | `26414_0` (`kp1024-k2048-baseline`), `26414_1` (`kp1536-k3072-mid`), `26414_2` (`kp2048-k4096-high`), `26414_3` (`kp1024-k4096-korniahigh`) |
