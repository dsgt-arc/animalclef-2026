# Results: 009-kb-upper-coverage-sweep

**Date Completed**: YYYY-MM-DD
**Author**: evan

## Summary

[One-line conclusion about best high-coverage retrieval setting.]

**Verdict**: [confirmed | rejected | inconclusive]

## Per-Dataset ARI Table

| Setting | Lynx ARI | Salamander ARI | SeaTurtle ARI | Notes |
|---------|----------|----------------|---------------|-------|
| k400-b400-mutual |  |  |  |  |
| k500-b300-mutual |  |  |  |  |
| k500-b500-mutual |  |  |  |  |

## Coverage and Runtime

| Setting | Dataset | Runtime (s) | test_knn_pairs | test_local_pairs | graph.mean_degree | #Clusters | #Singletons |
|---------|---------|-------------|----------------|------------------|-------------------|-----------|-------------|
| [config] | [dataset] | [value] | [value] | [value] | [value] | [value] | [value] |

## Analysis

[Interpret whether higher retrieval coverage helped or over-connected clustering.]

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/all/009-kb-upper-coverage-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/all/009-kb-upper-coverage-sweep/artifacts/*` |
| ARI summary | `python experiments/all/collect_ari_table.py --root experiments/all --format md` |

## Next Steps

- [ ] Promote winning `k,b` pair into follow-up sweeps.
- [ ] Re-run winner with additional seed for stability.
