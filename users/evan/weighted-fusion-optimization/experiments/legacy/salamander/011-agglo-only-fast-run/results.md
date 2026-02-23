# Results: 011-agglo-only-fast-run

**Status**: running
**Date Started**: 2026-02-22
**Author**: evan

## Summary

Pending run completion.

Current queue status: running (`R`) on `node01` as of 2026-02-22.

## Run Tracking

| Item | Value |
|------|-------|
| Config | `experiments/salamander/011-agglo-only-fast-run/config.yaml` |
| Script | `experiments/salamander/011-agglo-only-fast-run/train.sbatch` |
| Output root | `experiments/salamander/011-agglo-only-fast-run/artifacts` |
| Job ID | `26547` |

## Notes

- Fast run settings:
  - agglomerative clustering only
  - reduced caps (`calib_max_total=160`, `val_max_total=260`)
  - reduced keypoint budgets (`local_max_kp=768`, `kornia_max_kp=1536`)
