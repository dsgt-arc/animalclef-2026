# Proposal: 007-salamander-shortlist-rerank-sweep

**Status**: ready-to-run
**Created**: 2026-03-15
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` shortlist generation and rerank behavior on top of the current reviewed best full stack
- Decision target: whether changing `retrieval.k`, `retrieval.b`, `retrieval.mutual_knn`, or `retrieval.rerank` improves Salamander ARI enough to justify changing the current default retrieval regime

## Current Setup Status

- This materializes backlog item `SAL-06`.
- The current reviewed Salamander anchor is still `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep` variant `tta-vflip`, with 5-fold mean `ari_selected=0.2821`.
- The base stack here is intentionally pinned to that current best-known anchor:
  - `sam3_masked_rgb_square_pad`
  - MegaDescriptor-L-384 with `tta_vflip=true`
  - raw `wt_aliked_lg`
  - `equal_average` fusion with `rank` normalization
  - `components` clustering
- Older graph experiments in `04-retrieval-graph/002b` and `003` are useful range-finders, but they were run before the current Salamander stack stabilized and should be treated as stale guidance rather than current defaults.

## Hypothesis

The current Salamander control uses `k=50`, `b=50`, `mutual_knn=true`, and no retrieval rerank. That is a sensible default, but it may not be the best operating point now that the pipeline uses:

- stronger masked square-pad preprocessing
- global `tta_vflip`
- a strong single raw ALIKED local channel

Two main failure modes are plausible:

1. **Shortlist recall bottleneck**: same-ID neighbors are missing from the top retrieval neighborhood, so local matching never gets a chance to help.
2. **Graph precision bottleneck**: the current graph and local shortlist are too dense, causing false bridges and merge-heavy clustering.

This experiment tests both sides directly:

- smaller `b` to cut noisy local pairs without changing the global graph
- deeper `k` to recover missed true mates
- non-mutual pairing to see whether Salamander still prefers asymmetric neighborhoods on the current stack
- k-reciprocal/Jaccard reranking to refine the retrieval matrix before both graph building and local pair selection

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which does not use this repo’s current local stack
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`
- Previous best-known for target species/stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md), with `k=50`, `b=50`, `mutual_knn=true`, `rerank=none`
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md), Salamander current-best row

## Background

### What the source code is actually doing

The retrieval-side controls are now explicit in the staged pipeline:

- `retrieval.k` determines the global kNN neighborhood used to build the connectivity graph.
- `retrieval.b` trims that same neighborhood down to the top-`b` candidates used for local matching.
- `retrieval.mutual_knn` decides whether those pair sets are mutual-only or asymmetric.
- `retrieval.rerank.method=k_reciprocal_jaccard` rewrites the dense global similarity matrix before both of those steps.

That means this experiment can isolate three different questions that older sweeps partly conflated:

1. does Salamander want a larger graph than local matcher budget?
2. does it want a smaller local shortlist than the retrieval graph?
3. does reranking help because the ranking itself is weak, or does it just add cost without improving ARI?

### Why this experiment is worth doing now

Local AnimalCLEF evidence and external literature both support doing this before clustering or learned fusion:

- The 2025 first-place AnimalCLEF system gained most from stronger upstream retrieval/matching pieces before later clustering decisions.
- The 2025 runner-up explicitly reported modest but real value from retrieval-side refinement, while also noting that graph-style downstream modeling can hurt if the input affinities are not already strong.
- k-reciprocal reranking is a standard unsupervised way to refine neighborhood structure, but its gains are usually incremental, not transformative. That makes it a good controlled sweep, not a reason to abandon the current stack.

## Method

### Approach

Hold preprocessing, global backbone, local ALIKED operating point, fusion, and clustering fixed. Sweep only retrieval graph and rerank settings around the current control. Run fold-0 discovery first, then confirm only the control plus the top one or two challengers with grouped 5-fold CV.

### Setup

| Component | Details |
|-----------|---------|
| Base config | [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/config.yaml) |
| Base anchor | [tta-vflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/generated_configs/tta-vflip.yaml) |
| Dataset | `SalamanderID2025` only |
| Global branch | `sam3_masked_rgb_square_pad` + MegaDescriptor-L-384 + `tta_vflip=true` |
| Local branch | raw `wt_aliked_lg` only |
| Fusion / clustering | `equal_average` + `rank` normalization, `components` threshold sweep |
| Discovery launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/train.sbatch) |
| CV launcher | [confirm_cv.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/confirm_cv.sbatch) |

### Procedure

1. Materialize discovery configs from the pinned base YAML.
2. Run fold-0 discovery over the full shortlist/rerank matrix.
3. Compare discovery outputs on ARI first, then on shortlist recall, graph diagnostics, and cluster profile.
4. Shortlist the control plus the strongest one or two challengers.
5. Run grouped 5-fold CV only on those shortlisted variants.
6. Promote a new default only if the CV result survives review.

### Discovery Matrix

The discovery sweep is intentionally centered on the current control and one-step deviations around it rather than a broad Cartesian grid.

| Variant | `k` | `b` | `mutual_knn` | `rerank` | Why it belongs |
|---------|-----|-----|--------------|----------|----------------|
| `control-k050-b050-mutual-on-raw` | `50` | `50` | `true` | `none` | exact current reviewed control |
| `k050-b050-mutual-off-raw` | `50` | `50` | `false` | `none` | checks whether older Salamander non-mutual behavior still matters |
| `k050-b030-mutual-on-raw` | `50` | `30` | `true` | `none` | same graph, smaller local shortlist |
| `k075-b050-mutual-on-raw` | `75` | `50` | `true` | `none` | moderate graph expansion while keeping local cost fixed |
| `k100-b050-mutual-on-raw` | `100` | `50` | `true` | `none` | larger graph expansion with the same local shortlist |
| `k100-b075-mutual-on-raw` | `100` | `75` | `true` | `none` | larger graph and larger local candidate set |
| `k050-b050-mutual-on-rr-k20-k6-l03` | `50` | `50` | `true` | `k_reciprocal_jaccard(20,6,0.3)` | rerank on the exact control |
| `k075-b050-mutual-on-rr-k20-k6-l03` | `75` | `50` | `true` | `k_reciprocal_jaccard(20,6,0.3)` | rerank with a slightly deeper graph |
| `k075-b050-mutual-on-rr-k30-k6-l03` | `75` | `50` | `true` | `k_reciprocal_jaccard(30,6,0.3)` | checks rerank sensitivity without widening the whole grid |

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| `ari_selected` | competition objective and promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| `pairwise_f1` / `bcubed_f1` | pair-level and cluster-level quality checks |
| `recall@10/20/50` | whether retrieval changes actually improve shortlist coverage |
| `val_local_pairs` | how much local matching work each setting creates |
| `cross_identity_edge_rate_after_prune` | graph purity on validation |
| `bridge_risk_rate_after_prune` | graph fragility / merge-risk proxy |
| `largest_cluster_share_test` | test-time over-merge diagnostic |
| rerank metadata | confirms when rerank was actually applied and with what effective parameters |

### Success Criteria

- Confirm if: at least one challenger beats the control on fold-0 `ari_selected`.
- Promote for CV if: a challenger improves ARI by `>= 0.01`, or lands within `0.005` while clearly improving shortlist recall or reducing merge-risk diagnostics.
- Reject if: settings only improve recall while degrading ARI, or reranking adds cost without clear ARI or graph-safety benefit.

### Decision Rule

- ARI decides promotion, not recall alone.
- If two settings are near-tied on ARI, prefer the one with lower bridge risk or smaller largest-cluster share.
- Do not update working knowledge from discovery alone.
- If `SAL-05` later produces a better reviewed multiview global base, re-run only the best one or two SAL-06 finalists on that new base instead of repeating the entire sweep.

## Limitations

- This experiment keeps the local ALIKED operating point fixed even though `SAL-08` is still running; if `SAL-08` finds a materially better local setting, the top SAL-06 result may need a small replay.
- Retrieval reranking here is unsupervised and global-only; a null result does not rule out later AQE/DBA or learned graph refinements.
- Older retrieval experiments were done on earlier pipeline states, so this experiment is the authoritative rerun for the current Salamander stack.
