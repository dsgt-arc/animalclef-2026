# Retrieval Graph Experiments

This folder tracks experiments that change candidate generation and graph structure before local matching and clustering.

## Scope

- `retrieval.k` and `retrieval.b`
- mutual vs non-mutual neighbor graphs
- candidate recall vs graph precision tradeoffs
- graph pruning and connectivity diagnostics
- species-specific shortlist settings

## Typical Questions

- Are same-ID pairs missing because shortlist recall is too low?
- Are giant components caused by overly dense graphs?
- Does each species need a different graph regime?

## Active Experiments

- [007-salamander-shortlist-rerank-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep): current Salamander retrieval graph and rerank follow-up pinned to the reviewed `008` `tta-vflip` winner
- [008-global-backbone-shortlist-coverage-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit): cross-species MegaDescriptor versus Miew shortlist-coverage audit with same-ID pair recall, PR curves, and `mAP@10/100/300`
- [009-dual-global-combination-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit): species-specific single-vs-dual global shortlist audit comparing equal-weight similarity fusion against concatenated embeddings under the same RET-01 metrics
- [010-xfeat-shortlist-augmentation-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit): retrieval-only XFeat follow-up that tests pooled XFeat shortlist rescue and reciprocal-rank fusion against the current global controls under the best current species-specific preprocessing fixtures
- [011-tiled-global-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit): tiled global retrieval audit that tests whether regional crops rescue missed shortlist pairs before local matching
- [012-salamander-spot-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit): Salamander-only shortlist audit for spot-geometry and spot-masked auxiliary retrieval branches
- [013-salamander-xfeat-preproc-threshold-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep): Salamander-only XFeat follow-up testing tighter crop, bbox-crop, single-scale extraction, and lower cosine thresholds at `B=300`
- [014-salamander-mamba-jamma-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit): Salamander NxN matcher audit comparing MambaGlue and JamMa against the MegaDescriptor + SAM3 square-pad + vflip control at `B=300`

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and record graph diagnostics in `results.md`.
