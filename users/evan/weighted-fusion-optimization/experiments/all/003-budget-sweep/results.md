# Results: 003-budget-sweep

**Date Completed**: YYYY-MM-DD
**Author**: evan

## Summary

[One-line summary of budget sensitivity and chosen operating point.]

**Verdict**: [confirmed | rejected | inconclusive]

## Per-Dataset ARI Table

| Budget (B) | Lynx ARI | Salamander ARI | SeaTurtle ARI | Notes |
|------------|----------|----------------|---------------|-------|
| 5 |  |  |  |  |
| 10 |  |  |  |  |
| 20 |  |  |  |  |
| 50 |  |  |  |  |
| 100 |  |  |  |  |
| 300 |  |  |  |  |

## Runtime and Fragmentation

| Budget (B) | Dataset | Runtime (s) | #Clusters | #Singletons | Pairwise Recall |
|------------|---------|-------------|-----------|-------------|-----------------|
| [B] | [dataset] | [value] | [value] | [value] | [value] |

## Analysis

[Interpret the ARI/runtime tradeoff and recommended budget setting.]

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/all/003-budget-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/all/003-budget-sweep/artifacts/*` |
| ARI summary | `python experiments/all/collect_ari_table.py --root experiments/all --format md` |

## Next Steps

- [ ] [Follow-up action 1]
- [ ] [Follow-up action 2]
