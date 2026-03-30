# Reference: scikit-learn Agglomerative Clustering Connectivity Warning

**Source**: https://scikit-learn.org/1.4/auto_examples/cluster/plot_agglomerative_clustering.html
**Date Captured**: 2026-03-20
**Type**: documentation
**Why It Matters Here**: This repo uses `AgglomerativeClustering(linkage="average", connectivity=...)`, and scikit-learn documents that connectivity constraints can change average linkage behavior in ways that matter for ARI-sensitive clustering decisions.

## Summary

The scikit-learn agglomerative clustering example explicitly warns that adding a sparse connectivity graph to average-linkage clustering can make the result behave more like brittle single linkage, especially when the graph is disconnected or only locally dense. That is directly relevant to this workspace because the `agglo` backend is currently used as an ARI-facing clustering option on retrieval-induced sparse graphs. The note supports treating some agglo regressions as backend behavior rather than automatically blaming the fusion or matcher stages.

## Key Takeaways

- scikit-learn documents that average and complete linkage can become unstable or effectively single-linkage-like when a sparse connectivity graph is supplied.
- Disconnected connectivity graphs trigger tree completion behavior, which means the connectivity matrix is not a hard constraint on final merges.
- Retrieval-graph sparsity can therefore alter clustering behavior in ways that are not obvious from threshold settings alone.

## Evidence Or Claims Worth Testing

- If `agglo` underperforms `components` or `leiden` on the same fused scores, the cause may be scikit-learn's connectivity completion behavior rather than the upstream similarity matrix.
- `agglo` experiments should be audited on graph connected-component structure before treating their ARI as a clean measure of fusion quality.
- A constrained-graph backend with clearer semantics may be safer than scikit-learn average-linkage agglo for shortlist-derived graphs.

## Connections

- Related experiments: [experiments/08-clustering](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test, as a caution on `agglo` interpretation rather than as a blanket ban.
- Concrete follow-up: add an `agglo`-vs-`components` review note or experiment that logs connected-component counts and flags when sklearn completes disconnected graphs.

## Confidence And Limits

- Confidence: high
- Main limitation: this is sklearn behavior guidance, not AnimalCLEF-specific benchmark evidence.

## Raw Notes

- The upstream example warns that average linkage with connectivity can enhance the "rich getting richer" effect and approach single-linkage-like behavior on sparse graphs.
- In local reproduction during review, sklearn also emitted the disconnected-connectivity tree completion warning on a sparse graph.
