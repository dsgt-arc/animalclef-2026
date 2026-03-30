# Salamander A0 Wildlife Paper-Faithful Ladder

This pack is the cleaned-up home for the raw-count, more WildFusion-style wildlife-tools single-channel Salamander ladder.

Use this directory when the question is:

- does a more paper-faithful raw match-count branch work better than the repo's current `match_ratio` branch?
- do calibration methods rescue raw count scoring enough to beat the reviewed ratio-based control?

This folder keeps the "paper-faithful" branch separate from the main [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder).

Pinned differences from the default Phase B branch:

- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- same raw A0 `k300_b300` base
- same single-channel ARI and calibration ladder

## Main Entry Point

- [submit_wildlife_paper_faithful.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/submit_wildlife_paper_faithful.sbatch)

## Example

Run only `wt_aliked_lg` with `cal-none` on the raw-count branch:

```bash
CHANNEL_NAMES_CSV=wt_aliked_lg \
CALIBRATION_METHODS_CSV=none \
CONFIG_NAMES_CSV=004-sal17faithful-k300_b300-ari_wt-wt-aliked-lg-cal-none \
sbatch experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/submit_wildlife_paper_faithful.sbatch
```

Run the full raw-count `cal-none` five-channel phase:

```bash
CALIBRATION_METHODS_CSV=none \
sbatch experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/submit_wildlife_paper_faithful.sbatch
```
