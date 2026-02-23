# Results: 008-channel-dependence-ablation

**Date Completed**: 2026-02-21
**Author**: evan

## Summary

Channel dependence is strong: `wt_superpoint_lg` is critical, `wt_aliked_lg` appears non-essential or harmful in this configuration, and neither wildlife-only nor kornia-only is competitive.

**Verdict**: confirmed

## Sweep Table

| Setting | Active Channels | Runtime (s) | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | Notes |
|---------|------------------|-------------|-----|-------------|------------------|------------|-----------|-------------|-------|
| all-channels | wt + kornia | 931 | 0.3771 | 0.3775 | 0.2393 | 0.8611 | 611 | 557 | reference |
| no-superpoint | wt_aliked + wt_disk + kornia | 842 | 0.3375 | 0.3380 | 0.2179 | 0.8510 | 603 | 535 | clear drop, superpoint matters |
| no-aliked | wt_superpoint + wt_disk + kornia | 844 | 0.3974 | 0.3978 | 0.2571 | 0.8653 | 614 | 561 | best metrics in this sweep |
| wildlife-only | wt_superpoint + wt_aliked + wt_disk | 536 | 0.2035 | 0.2048 | 0.2143 | 0.8337 | 572 | 505 | large quality drop |
| kornia-only | kornia_keynet + kornia_disk | 427 | 0.1093 | 0.1111 | 0.1571 | 0.7773 | 511 | 402 | worst quality; alpha collapsed to global |

## Analysis

This ablation shows the current fusion setup is not robustly "all channels help":

- Removing `wt_superpoint_lg` hurts substantially (`ARI 0.3771` -> `0.3375`).
- Removing `wt_aliked_lg` improves metrics (`ARI 0.3974`), suggesting `wt_aliked_lg` may inject noise under current calibration/fusion settings.
- Wildlife-only and kornia-only both underperform badly; mixed channel families are still needed.

What seems amiss:

- The best run in this sweep excludes `wt_aliked_lg`, while earlier sweeps sometimes favored it heavily; this inconsistency indicates calibration/fusion instability and possible channel-interaction sensitivity.

Recommendation:

- For next salamander runs, test a trimmed default: `wt_superpoint_lg + wt_disk_lg + both Kornia`.
- Keep `wt_superpoint_lg` enabled unless a stable substitute is found.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/008-channel-dependence-ablation/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/008-channel-dependence-ablation/artifacts/*` |
| Job IDs | `26415_0` (`all-channels`), `26415_1` (`no-superpoint`), `26415_2` (`no-aliked`), `26415_3` (`wildlife-only`), `26415_4` (`kornia-only`) |
