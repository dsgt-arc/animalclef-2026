# Salamander A0 Score-Mode Calibration Route Decision

This pack is the dedicated route-decision experiment for the question:

- should the Salamander wildlife-tools branch stay on `match_ratio`?
- does `platt` or `isotonic` improve `match_ratio`?
- can calibrated raw counts rescue the paper-faithful branch?

This folder is intentionally narrower than the broader wildlife ladders:

- [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder) is the main wildlife-tools ladder
- [003-salamander-a0-wildlife-paper-faithful-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder) is the raw-count branch

This `004` pack exists to answer the route question with the smallest rigorous matrix.

## Phase 1: ALIKED Route Decision

Run these four jobs one at a time:

```bash
CHANNEL_NAME=wt_aliked_lg SCORE_ROUTE=ratio CAL_METHOD=platt \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

```bash
CHANNEL_NAME=wt_aliked_lg SCORE_ROUTE=ratio CAL_METHOD=isotonic \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

```bash
CHANNEL_NAME=wt_aliked_lg SCORE_ROUTE=raw CAL_METHOD=platt \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

```bash
CHANNEL_NAME=wt_aliked_lg SCORE_ROUTE=raw CAL_METHOD=isotonic \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

## Phase 2: DISK Tiebreak / Route Confirmation

Run only if needed:

- if calibrated raw `ALIKED` becomes competitive
- or if calibrated ratio `ALIKED` does not clearly beat the existing `match_ratio + none` control

```bash
CHANNEL_NAME=wt_disk_lg SCORE_ROUTE=ratio CAL_METHOD=platt \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

```bash
CHANNEL_NAME=wt_disk_lg SCORE_ROUTE=ratio CAL_METHOD=isotonic \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

```bash
CHANNEL_NAME=wt_disk_lg SCORE_ROUTE=raw CAL_METHOD=platt \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

```bash
CHANNEL_NAME=wt_disk_lg SCORE_ROUTE=raw CAL_METHOD=isotonic \
sbatch experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/submit_route_decision.sbatch
```

## What This Uses

- same raw A0 `k300_b300` base
- same wildlife-tools single-channel ARI path
- route switch:
  - `ratio` -> `local.match_score_mode=match_ratio`, repo default normalization
  - `raw` -> `local.match_score_mode=matches`, `fusion.uncalibrated_local_normalization=none`

## Promotion Logic

- If `match_ratio + platt` or `match_ratio + isotonic` beats the current `match_ratio + none` control, stay on the ratio route and keep calibrating winners.
- If `raw + platt` or `raw + isotonic` beats the best ratio-calibrated result, raw becomes the live route and should get a narrow follow-up.
- If the best raw result is still clearly behind ratio, stop spending time on raw counts.
- Use grouped 5-fold CV only after a single-fold winner is clear.
