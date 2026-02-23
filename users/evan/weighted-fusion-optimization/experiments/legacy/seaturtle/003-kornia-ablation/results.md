# Results: 003-kornia-ablation

**Date Completed**: Not run yet  
**Author**: evan

## Summary

This ablation has not been launched yet in the SeaTurtle staged queue.

**Verdict**: pending

## Planned Observations

### Configs To Evaluate

| Config Key | Purpose |
|-----------|---------|
| `no-kornia` | Wildlife-tools only |
| `keynet-only` | Single Kornia channel isolation |
| `disk-only` | Single Kornia DISK isolation |
| `both-kornia` | Kornia channels without wildlife-tools |

## Analysis

This sweep will quantify how much Kornia channels contribute on SeaTurtle and whether one Kornia family is dominant.

### Confounders

- No SeaTurtle run artifacts exist yet for this experiment.

## Artifacts

| Type | Location |
|------|----------|
| Configs | `experiments/seaturtle/003-kornia-ablation/configs/` |
| Planned logs | `experiments/seaturtle/003-kornia-ablation/artifacts/slurm-*.out` |
| Job ID | Not assigned |

## Next Steps

- [ ] Submit `sbatch experiments/seaturtle/003-kornia-ablation/train.sbatch`.
- [ ] Cross-check against `008-channel-dependence-ablation` conclusions.

**Leads to**: channel-pruning decisions and runtime reduction options
