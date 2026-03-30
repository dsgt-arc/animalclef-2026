# Salamander A0 Finalist Fusion

This pack is the cleaned-up home for the raw-A0 Salamander finalist fusion phase from `SAL-17`.

Use this directory when the question is:

- does the best diverse pair beat the best single channel?
- does `powell_linear` beat `equal_average` when evaluated fairly on `agglo`?
- which exact finalist channel mix deserves 5-fold confirmation?

## Main Entry Point

- [submit_finalist_fusion.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/001-salamander-a0-finalist-fusion/submit_finalist_fusion.sbatch)

## Example

Run one finalist fusion config on fold `0`:

```bash
CHANNEL_NAMES_CSV=wt_aliked_lg,kornia_disk_lg \
CALIBRATION_METHODS_CSV=none \
FUSION_METHODS_CSV=equal_average \
CONFIG_NAMES_CSV=004-sal17-k300_b300-finalist_fusion-wt-aliked-lg--kornia-disk-lg-cal-none-fusion-equal-average \
sbatch experiments/07-fusion/001-salamander-a0-finalist-fusion/submit_finalist_fusion.sbatch
```

Confirm a winner with grouped CV:

```bash
RUNNER_KIND=cross_val \
CHANNEL_NAMES_CSV=wt_aliked_lg,kornia_disk_lg \
CALIBRATION_METHODS_CSV=none \
FUSION_METHODS_CSV=powell_linear \
CONFIG_NAMES_CSV=004-sal17-k300_b300-finalist_fusion-wt-aliked-lg--kornia-disk-lg-cal-none-fusion-powell-linear \
sbatch experiments/07-fusion/001-salamander-a0-finalist-fusion/submit_finalist_fusion.sbatch
```
