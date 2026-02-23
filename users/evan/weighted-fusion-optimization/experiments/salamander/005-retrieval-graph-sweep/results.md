# Results: 005-retrieval-graph-sweep

**Date Completed**: 2026-02-21
**Author**: evan

## Summary

Increasing shortlist/graph coverage helped up to a point: `b100-k200-mutual` gave the best ARI and pairwise recall with moderate runtime cost, while very high coverage (`b150` or `k300`/union graph) gave diminishing returns or reduced ARI.

**Verdict**: confirmed

## Sweep Table

| Setting | Runtime (s) | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | test_local_pairs | Notes |
|---------|-------------|-----|-------------|------------------|------------|-----------|-------------|------------------|-------|
| b050-k200-mutual | 1049 | 0.3974 | 0.3978 | 0.2571 | 0.8653 | 613 | 560 | 7829 | baseline |
| b100-k200-mutual | 1530 | 0.4072 | 0.4076 | 0.2679 | 0.8656 | 605 | 550 | 16511 | best ARI/recall tradeoff |
| b150-k200-mutual | 2012 | 0.4063 | 0.4067 | 0.2607 | 0.8666 | 608 | 552 | 23987 | tiny gain vs b100, much slower |
| b100-k300-mutual | 1598 | 0.3878 | 0.3883 | 0.2607 | 0.8569 | 585 | 509 | 16552 | more merges, lower ARI |
| b100-k300-union | 3257 | 0.4017 | 0.4022 | 0.2643 | 0.8625 | 594 | 525 | 54423 | very dense graph, highest cost |

## Analysis

Coverage effects were real but not monotonic:

- Moving from `b=50` to `b=100` at `k=200, mutual=true` approximately doubled local pair scoring (`7829` -> `16511`) and improved ARI (`+0.0098`) and pairwise recall (`+0.0107`).
- Increasing to `b=150` further increased local pairs (`23987`) but did not improve ARI over `b=100` (slightly lower), indicating diminishing returns.
- Increasing neighborhood size to `k=300` with mutual KNN increased KNN graph density (`30601` -> `51557` edges) and reduced singletons (`560` -> `509`), but ARI dropped to `0.3878`, suggesting over-connection/noisier merges.
- Disabling mutual KNN (`k=300, b=100, union`) created a very dense graph (`157018` KNN edges, `54423` local pairs) and the largest runtime (`3257s`), with only modest metric gains over baseline and no improvement over `b100-k200-mutual`.

Recommendation:

- Use `b100-k200-mutual` as the default salamander retrieval setting.
- Use `b100-k300-mutual` only for a recall/singleton-focused branch where lower ARI is acceptable.
- Avoid `k300` union graph as a default due to very high cost for limited quality gain.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/005-retrieval-graph-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/005-retrieval-graph-sweep/artifacts/*` |
| Job IDs | `26413_0` (`b050-k200-mutual`), `26413_1` (`b100-k200-mutual`), `26413_2` (`b150-k200-mutual`), `26413_3` (`b100-k300-mutual`), `26413_4` (`b100-k300-union`) |
