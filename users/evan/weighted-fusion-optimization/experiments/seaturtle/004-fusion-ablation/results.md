# Results: 004-fusion-ablation

**Date Completed**: Not run yet  
**Author**: evan

## Summary

This fusion-method ablation has not been launched yet in the SeaTurtle staged queue.

**Verdict**: pending

## Planned Observations

### Configs To Evaluate

| Config Key | Fusion Strategy |
|-----------|-----------------|
| `avg-single-aliked` | Simple average with minimal local channels |
| `avg-multi` | Average over multiple channels |
| `bagging-multi` | `powell_linear` learned fusion |

## Analysis

The goal is to confirm whether learned fusion remains beneficial on SeaTurtle versus fixed averaging.

### Confounders

- No SeaTurtle run artifacts exist yet for this experiment.

## Artifacts

| Type | Location |
|------|----------|
| Configs | `experiments/seaturtle/004-fusion-ablation/configs/` |
| Planned logs | `experiments/seaturtle/004-fusion-ablation/artifacts/slurm-*.out` |
| Job ID | Not assigned |

## Next Steps

- [ ] Submit `sbatch experiments/seaturtle/004-fusion-ablation/train.sbatch`.
- [ ] Compare directly against current `powell_linear` baseline.

**Leads to**: final fusion-method choice
