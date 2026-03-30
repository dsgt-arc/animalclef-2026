# Salamander A0 Wildlife Calibration Ladder

This pack is the cleaned-up home for the wildlife-tools single-channel ARI and calibration stage from `SAL-17`.

Use this directory when the question is:

- does `wt_*` channel `X` improve `ari_selected` over raw A0?
- does `none`, `platt`, or `isotonic` help that specific channel?

This folder keeps wildlife-tools calibration work separate from:

- local matcher screening in `05-local-matching`
- Kornia calibration work
- finalist fusion

Default Phase B materialization now includes all five wildlife-tools single-channel runs on the selected branch:

- `wt_sift_lg`
- `wt_disk_lg`
- `wt_aliked_lg`
- `wt_loftr`
- `wt_superpoint_lg`

## Main Entry Point

- [submit_wildlife_calibration.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/submit_wildlife_calibration.sbatch)

## Example

Run only `wt_aliked_lg` with `cal-none`:

```bash
CHANNEL_NAMES_CSV=wt_aliked_lg \
CALIBRATION_METHODS_CSV=none \
CONFIG_NAMES_CSV=004-sal17-k300_b300-ari_wt-wt-aliked-lg-cal-none \
sbatch experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/submit_wildlife_calibration.sbatch
```

Later, if a winner deserves confirmation, add `RUNNER_KIND=cross_val`.
