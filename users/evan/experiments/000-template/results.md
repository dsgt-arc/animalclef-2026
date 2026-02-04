# Results: [Experiment Name]

**Date Completed**: YYYY-MM-DD
**Author**: evan

## Summary

[One-line: what happened? Did the hypothesis hold?]

**Verdict**: [confirmed | rejected | inconclusive]

## Observations

### Quantitative

| Metric | Baseline | Result | Delta |
|--------|----------|--------|-------|
| [metric 1] | [value] | [value] | [+/-] |
| [metric 2] | [value] | [value] | [+/-] |

### Qualitative

- [Observation 1]
- [Observation 2]

## Analysis

[What do these results mean? Why did we get this outcome?]

### Confounders

[What might have affected the results? Any issues during execution?]

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/<id>/artifacts/` |
| Results JSON | `~/scratch/animalclef/processed/<dataset_slug>/results_*` |
| Timing JSON | `~/scratch/animalclef/processed/<dataset_slug>/*_timing.json` |
| Checkpoints | [path on cluster or N/A] |
| Weights | [path or W&B link] |
| Job ID | [SLURM job ID] |

## Next Steps

- [ ] [Follow-up action 1]
- [ ] [Follow-up action 2]

**Leads to**: [new concepts, experiments, or code changes]
