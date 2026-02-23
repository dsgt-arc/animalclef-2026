# SeaTurtle Status

Last updated: 2026-02-22 10:08:02 EST

## Current State

- No active SeaTurtle jobs are currently in queue (`squeue` empty for `26458-26463`).
- Completed chain from 2026-02-22:
  - `26458` `001-seaturtle-only`: `COMPLETED`
  - `26459_[0-2]` `009-global-ensemble-sweep`: `COMPLETED`
  - `26460_[0-4]` `005-retrieval-graph-sweep`: `COMPLETED`
  - `26461_[0-3]` `007-calibration-density-sweep`: `COMPLETED`
  - `26462_[0-4]` `008-channel-dependence-ablation`: `COMPLETED`
  - `26463_[0-1]` `010-tta-hflip-sweep`: `COMPLETED`

## Best Results So Far (SeaTurtleID2022 Validation)

- Best overall: `007 p24-c800`
  - ARI: `0.741379`
  - Pairwise F1: `0.742297`
  - B-cubed F1: `0.872903`
- Best global-model setup: `009 miew-mega`
  - ARI: `0.725827`
  - Pairwise F1: `0.726736`
  - B-cubed F1: `0.859681`
- Retrieval sweep outcome: keep `k=200`, `b=50`, `mutual_knn=true`

## Baseline Config Update Applied

- `experiments/seaturtle/001-seaturtle-only/config.yaml` was updated to strongest validated calibration settings:
  - `data.dataset_caps.SeaTurtleID2022.calib_max_total: 800`
  - `calibration.positive_pairs_per_id: 24`
- This updated `001` baseline has **not** been re-run yet.
- Pending experiments were also rebased to champion defaults where appropriate:
  - `experiments/seaturtle/002-b-sweep/configs/*.yaml`
  - `experiments/seaturtle/003-kornia-ablation/configs/*.yaml`
  - `experiments/seaturtle/004-fusion-ablation/configs/*.yaml`
  - `experiments/seaturtle/006-keypoint-sweep/configs/*.yaml`

## Next Experiments To Run (Priority Order)

1. Re-run updated baseline:
   - `sbatch experiments/seaturtle/001-seaturtle-only/train.sbatch`
   - Purpose: establish new canonical baseline with `p24-c800` calibration density.
2. Run pending targeted sweeps on top of updated baseline:
   - `sbatch experiments/seaturtle/004-fusion-ablation/train.sbatch`
   - `sbatch experiments/seaturtle/006-keypoint-sweep/train.sbatch`
   - Purpose: optimize fusion/compute tradeoff after strongest calibration update.
3. Run remaining pending broad sweeps:
   - `sbatch experiments/seaturtle/002-b-sweep/train.sbatch`
   - `sbatch experiments/seaturtle/003-kornia-ablation/train.sbatch`
4. Launch multi-seed stability check on top 2-3 configs:
   - target: mean ARI and variance across seeds (recommended seeds: `42, 52, 62`)

## Notes Before Final Submission

- Current SeaTurtle sweeps are single-dataset runs. `submission.csv` contains fallback rows (`cluster_error_*`) for datasets not included in `data.datasets`.
- For final competition submission, run full dataset configuration (not SeaTurtle-only debug config).

## Quick Commands

```bash
squeue -j 26458,26459,26460,26461,26462,26463
sacct -j 26458,26459,26460,26461,26462,26463 --format=JobID,JobName%30,State,ExitCode,Elapsed,Start,End -P
```
