# Calibration Experiments

This folder tracks experiments that convert raw similarity scores into better behaved probabilities or affinities.

## Scope

- `calibration.method` sweeps
- isotonic vs Platt-style calibration
- pair sampling strategy and calibration subset sizing
- per-channel calibrator coverage diagnostics
- known-vs-unknown confidence calibration for later lookup stages

## Typical Questions

- Does calibration improve clustering stability?
- Which channels calibrate reliably with limited labeled pairs?
- Are poor results caused by bad scores or bad clustering?

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and compare both validation ARI and calibration diagnostics.

## Active Experiments

- `001-salamander-a0-wildlife-calibration-ladder`: dedicated raw-A0 Salamander wildlife-tools single-channel ARI and `none/platt/isotonic` calibration ladder.
- `002-salamander-a0-kornia-calibration-ladder`: dedicated raw-A0 Salamander Kornia single-channel ARI ladder on the raw-count route, with calibrated runs (`platt,isotonic`) as the default path and `none` only by explicit override.
- `003-salamander-a0-wildlife-paper-faithful-ladder`: dedicated raw-A0 Salamander wildlife-tools branch that pins raw match counts and disables uncalibrated rank normalization to better approximate the public WildFusion-style score path.
- `004-salamander-a0-score-mode-calibration-route-decision`: narrow Salamander route-decision matrix that compares calibrated `match_ratio` against calibrated raw counts before broader follow-up.
- `005-salamander-a0-kornia-tuning-ladder`: staged Salamander Kornia operating-point pack that tunes `kornia_disk_lg` and `kornia_disk_smnn` budgets first, then reuses selected configs for grouped CV.
- `006-salamander-a0-wtdisk-isotonic-pchip-check`: narrow grouped-CV check that holds the reviewed `wt_disk_lg` raw-count control fixed and compares `platt`, plain `isotonic`, and new `isotonic_pchip`.
