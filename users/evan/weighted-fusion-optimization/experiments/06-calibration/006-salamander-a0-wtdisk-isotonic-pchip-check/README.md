# Salamander A0 `wt_disk_lg` Isotonic-PCHIP Check

This experiment is the narrow follow-up to the WildFusion PCHIP question.

It keeps the current grouped-CV Salamander wildlife single-channel control fixed:

- channel: `wt_disk_lg`
- route: raw counts via `local.match_score_mode=matches`
- preprocessing: raw A0
- retrieval: `k=300`, `b=300`
- clustering: `components`

and compares only the calibrator:

- `platt`
- `isotonic`
- `isotonic_pchip`

## Launch

Run one grouped-CV job per config:

```bash
CONFIG_NAME=wtdisk-matches-platt \
sbatch experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/submit_pchip_check.sbatch
```

```bash
CONFIG_NAME=wtdisk-matches-isotonic \
sbatch experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/submit_pchip_check.sbatch
```

```bash
CONFIG_NAME=wtdisk-matches-isotonic-pchip \
sbatch experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/submit_pchip_check.sbatch
```

## Decision Rule

- If `isotonic_pchip` does not beat plain `isotonic`, PCHIP is not the missing explanation.
- If `isotonic_pchip` beats plain `isotonic` but still loses to `platt`, then PCHIP matters but does not overturn the Salamander calibrator decision.
- Only if `isotonic_pchip` beats `platt` on grouped CV should it be promoted into a broader multichannel follow-up.
