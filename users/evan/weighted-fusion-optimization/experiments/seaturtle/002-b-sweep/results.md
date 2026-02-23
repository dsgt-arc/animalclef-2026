# Results: 002-b-sweep

**Date Completed**: Not run yet  
**Author**: evan

## Summary

This sweep has not been launched yet in the SeaTurtle staged queue.

**Verdict**: pending

## Planned Observations

### Configs To Evaluate

| Config Key | Retrieval b | Notes |
|-----------|-------------|-------|
| `b025` | 25 | Lower local matching cost |
| `b050` | 50 | Baseline shortlist size |
| `b100` | 100 | Higher recall, higher runtime |

## Analysis

Expected purpose is to isolate shortlist-size sensitivity while keeping other knobs fixed.

### Confounders

- No SeaTurtle run artifacts exist yet for this experiment.

## Artifacts

| Type | Location |
|------|----------|
| Configs | `experiments/seaturtle/002-b-sweep/configs/` |
| Planned logs | `experiments/seaturtle/002-b-sweep/artifacts/slurm-*.out` |
| Job ID | Not assigned |

## Next Steps

- [ ] Submit `sbatch experiments/seaturtle/002-b-sweep/train.sbatch`.
- [ ] Compare against `001` baseline after completion.

**Leads to**: shortlist-size selection for final SeaTurtle config
