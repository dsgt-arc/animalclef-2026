# Salamander A0 Kornia Calibration Ladder

This pack is the cleaned-up home for the Kornia single-channel ARI and calibration stage from `SAL-17`.

It now defaults to the raw-count route:

- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- `CALIBRATION_METHODS_CSV=platt,isotonic`

Use this directory when the question is:

- does `kornia_*` channel `X` improve `ari_selected` over raw A0?
- how does `kornia_disk_lg` compare with `kornia_disk_adalam` and `kornia_disk_smnn`?
- does `platt` or `isotonic` help that specific Kornia channel on the raw-count route?

## Main Entry Point

- [submit_kornia_calibration.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/submit_kornia_calibration.sbatch)

## Example

Run only `kornia_disk_lg` with `platt` on the raw-count route:

```bash
CHANNEL_NAMES_CSV=kornia_disk_lg \
CONFIG_NAMES_CSV=004-sal17kraw-k300_b300-ari_kornia-kornia-disk-lg-cal-platt \
sbatch experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/submit_kornia_calibration.sbatch
```

If you really want an uncalibrated Kornia run, pass it explicitly:

```bash
CHANNEL_NAMES_CSV=kornia_disk_lg \
CALIBRATION_METHODS_CSV=none \
CONFIG_NAMES_CSV=004-sal17kraw-k300_b300-ari_kornia-kornia-disk-lg-cal-none \
sbatch experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/submit_kornia_calibration.sbatch
```
