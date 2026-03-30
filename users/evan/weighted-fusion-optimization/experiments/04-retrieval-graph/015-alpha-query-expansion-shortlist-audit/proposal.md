# Proposal: 015-alpha-query-expansion-shortlist-audit

**Status**: `in-progress`
**Created**: 2026-03-23
**Author**: Codex

## Objective

- Primary metric: one-way same-ID shortlist pair recall at `B`
- Target scope: stage-specific retrieval audit
- Decision target: determine whether cheap post-retrieval α-query expansion is strong enough to justify downstream ARI follow-up on the current best retrieval branch for each species

## Hypothesis

α-query expansion should increase large-budget shortlist recall on the strongest current retrieval branches by averaging each query with a few top retrieved neighbors. The lift should be strongest on SeaTurtle, where initial precision is already high, and less reliable on Lynx and Salamander unless expansion is gated to confident queries.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace retrieval baselines: [008-global-backbone-shortlist-coverage-audit/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md), [009-dual-global-combination-shortlist-audit/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- Previous best-known for target species/stage: current best shortlist controls from `RET-02` for Salamander and Lynx plus SeaTurtle dual `similarity_fuse`
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Background

`RET-01` and `RET-02` established strong species-specific shortlist controls, but they still leave a meaningful fraction of true pairs outside the retrieved graph at finite `B`, especially on Lynx and Salamander. α-query expansion is cheap enough to test as an experiment-local post-processing step before committing to heavier retrieval or local-matching changes.

## Method

### Approach

Reuse the retrieval-only shortlist coverage workflow from `RET-01` and `RET-02`, but add an experiment-local αQE stage that expands each query embedding with its top-`N` baseline neighbors, weighted by similarity raised to `α`, then re-queries the same gallery and recomputes shortlist metrics. The script evaluates baseline and αQE variants from the same extracted embeddings so the comparison isolates the expansion step.

### Setup

| Component | Details |
|-----------|---------|
| Data | `full_labeled_train` or `pipeline_val`; default configs target current best species-specific retrieval branches |
| Compute | one GPU per species run; expected runtime close to `RET-02` because αQE adds matrix math but no extra backbone forward pass |
| Dependencies | workspace `.venv`; no new `src/` dependencies |
| Code | experiment-local script under [scripts/run_alphaqe_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/scripts/run_alphaqe_shortlist_audit.py) |

### Procedure

1. Extract the same global embeddings used by the current shortlist control.
2. Build the baseline KNN graph and cache the top-`N` neighbors per query.
3. Form one or more αQE query variants and re-score the gallery.
4. Compare one-way and mutual recall at the requested `B` budgets plus `mAP@B` and expansion coverage.

### Variables

- **Independent**: `qe_alpha`, `qe_topn`, optional `qe_min_top1_score`, species branch
- **Dependent**: one-way `R@B`, mutual `R@B`, `mAP@B`, expanded-query rate, runtime
- **Controlled**: backbone, preprocessing, TTA, rerank setting, split protocol, dataset scope

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| One-way shortlist pair recall at `B` | direct measure of how many same-ID pairs reach the retrieved graph before mutual pruning |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Mutual shortlist pair recall at `B` | checks whether gains survive reciprocity |
| `mAP@B` | ranking quality under the same shortlist ceiling |
| Expanded-query rate | fraction of queries that actually receive αQE after optional top-1 gating |
| Runtime | confirms the technique stays cheap enough to matter |

### Baseline

Compare each αQE variant against the matched no-QE shortlist control from the same run and config.

### Success Criteria

- **Confirm if**: αQE raises one-way `R@500+` without a material collapse in `mAP@B`, especially on SeaTurtle or on threshold-gated Lynx / Salamander variants
- **Reject if**: recall gains are negligible, or expansion consistently degrades ranking / mutual recall on the same branch

### Decision Rule

- Promote αQE only as a retrieval-stage challenger first.
- Move to downstream ARI validation only if the recall lift is large enough to matter for the relevant species.
- Keep the method experiment-local unless it earns that promotion.

## Limitations

- This is still a retrieval-only audit, so shortlist gains do not automatically imply ARI gains.
- The source literature is landmark retrieval, so animal re-ID gains may be smaller and more threshold-sensitive.
