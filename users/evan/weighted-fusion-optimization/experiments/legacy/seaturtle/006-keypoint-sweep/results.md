# Results: 006-keypoint-sweep

**Date Completed**: Not run yet  
**Author**: evan

## Summary

This keypoint-budget sweep has not been launched yet in the SeaTurtle staged queue.

**Verdict**: pending

## Planned Observations

### Configs To Evaluate

| Config Key | Local Max KP | Kornia Max KP |
|-----------|---------------|---------------|
| `kp1024-k2048-baseline` | 1024 | 2048 |
| `kp1536-k3072-mid` | 1536 | 3072 |
| `kp2048-k4096-high` | 2048 | 4096 |
| `kp1024-k4096-korniahigh` | 1024 | 4096 |

## Analysis

This sweep targets quality/runtime tradeoff for local channels after selecting preferred retrieval and calibration settings.

### Confounders

- No SeaTurtle run artifacts exist yet for this experiment.

## Artifacts

| Type | Location |
|------|----------|
| Configs | `experiments/seaturtle/006-keypoint-sweep/configs/` |
| Planned logs | `experiments/seaturtle/006-keypoint-sweep/artifacts/slurm-*.out` |
| Job ID | Not assigned |

## Next Steps

- [ ] Submit `sbatch experiments/seaturtle/006-keypoint-sweep/train.sbatch`.
- [ ] Compare quality gain against runtime increase before adopting larger budgets.

**Leads to**: final keypoint-budget setting for production runs
